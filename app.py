
import base64
import io
import json
import re
import time
import zipfile
from pathlib import Path

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from openai import AzureOpenAI
from openpyxl.styles import PatternFill, Font, Alignment

st.set_page_config(page_title="Výkaz balení Vision OCR", layout="wide")
st.title("Výkaz balení → Excel přes Azure OpenAI Vision")
st.caption("Nahraj ZIP/fotky, zadej Azure OpenAI údaje a aplikace vytvoří jeden XLSX. SAP zakázka = přesně 10 číslic.")

SYSTEM_PROMPT = """Jsi specialista na čtení českých skladových formulářů z fotografií.
Úkolem je vytěžit tabulku z formuláře VÝKAZ BALENÍ.
Vrať pouze validní JSON podle zadaného schématu. Nepřidávej markdown ani komentáře.
Pokud si nejsi jistý, vyplň nejlepší odhad a nastav needs_review=true s důvodem.
Časy převáděj do formátu HH:MM. Příklady: 13⁵⁰ = 13:50, 14⁰⁵ = 14:05.
SAP zakázka má vždy přesně 10 číslic. Pokud nelze přečíst číslo jistě, označ řádek ke kontrole.
Podpis TL ignoruj, pokud není explicitně potřeba.
"""

USER_PROMPT = """Z fotografie formuláře vytěž tato data:
- datum
- smena
- zona
- řádky tabulky se sloupci: radek, zakazka_sap, zakaznik, balic, start, konec

Vrátit musíš POUZE JSON ve tvaru:
{
  "datum": "",
  "smena": "",
  "zona": "",
  "document_confidence": "high|medium|low",
  "rows": [
    {
      "radek": 1,
      "zakazka_sap": "",
      "zakaznik": "",
      "balic": "",
      "start": "HH:MM",
      "konec": "HH:MM",
      "confidence": "high|medium|low",
      "needs_review": false,
      "reason": ""
    }
  ]
}

Pravidla:
1. Prázdné řádky nevracej.
2. SAP zakázka musí být přesně 10 číslic.
3. Pokud SAP není přesně 10 číslic nebo je nejistý, needs_review=true.
4. Pokud chybí START/KONEC nebo čas nevypadá jako HH:MM, needs_review=true.
5. Pokud KONEC je dříve než START, needs_review=true.
6. Názvy zákazníků čti jako velká písmena, například MAN, SCANIA, DAIMLER, SDMO.
"""


def iter_uploaded_files(uploaded_files):
    files = []
    for up in uploaded_files:
        name = up.name
        data = up.read()
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for info in z.infolist():
                    if info.filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")):
                        files.append((Path(info.filename).name, z.read(info)))
        elif name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")):
            files.append((Path(name).name, data))
    return files


def image_to_data_url(image_bytes, max_side=1800, quality=88):
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img).convert("RGB")
    w, h = img.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        img = img.resize((int(w * scale), int(h * scale)))
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=quality, optimize=True)
    b64 = base64.b64encode(out.getvalue()).decode("utf-8")
    return f"data:image/jpeg;base64,{b64}", img.size


def extract_json_from_text(text):
    if not text:
        raise ValueError("Prázdná odpověď modelu")
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?", "", text).strip()
        text = re.sub(r"```$", "", text).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("Odpověď neobsahuje JSON objekt")
    return json.loads(text[start:end+1])


def normalize_time(value):
    if value is None:
        return ""
    s = str(value).strip()
    s = s.replace("O", "0").replace("o", "0")
    s = s.replace(".", ":").replace(",", ":").replace(";", ":")
    s = re.sub(r"[^0-9:]", "", s)
    if ":" in s:
        parts = [p for p in s.split(":") if p]
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            return f"{int(parts[0][-2:]):02d}:{int(parts[1][:2]):02d}"
    digits = re.sub(r"\D", "", s)
    if len(digits) == 3:
        return f"0{digits[0]}:{digits[1:]}"
    if len(digits) >= 4:
        return f"{digits[-4:-2]}:{digits[-2:]}"
    return s


def valid_time(value):
    if not isinstance(value, str) or not re.match(r"^\d{2}:\d{2}$", value):
        return False
    hh, mm = map(int, value.split(":"))
    return 0 <= hh <= 23 and 0 <= mm <= 59


def minutes(value):
    if not valid_time(value):
        return None
    hh, mm = map(int, value.split(":"))
    return hh * 60 + mm


def validate_row(row):
    reasons = []
    sap = re.sub(r"\D", "", str(row.get("zakazka_sap", "")))
    start = normalize_time(row.get("start", ""))
    konec = normalize_time(row.get("konec", ""))

    if not re.match(r"^\d{10}$", sap):
        reasons.append("SAP číslo musí mít přesně 10 číslic")
    if not str(row.get("zakaznik", "")).strip():
        reasons.append("chybí zákazník")
    if not valid_time(start):
        reasons.append("START není ve formátu HH:MM")
    if not valid_time(konec):
        reasons.append("KONEC není ve formátu HH:MM")
    sm = minutes(start)
    km = minutes(konec)
    if sm is not None and km is not None and km < sm:
        reasons.append("KONEC je dříve než START")
    if str(row.get("confidence", "")).lower() in ["low", "nízká"]:
        reasons.append("model označil řádek jako nízká jistota")
    if row.get("needs_review") is True and str(row.get("reason", "")).strip():
        reasons.append(str(row.get("reason", "")).strip())

    return sap, start, konec, sorted(set(reasons))


def analyze_image(client, deployment, api_version_note, image_bytes, file_name, max_side, detail, max_retries=3):
    data_url, size = image_to_data_url(image_bytes, max_side=max_side)
    last_error = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=deployment,
                temperature=0,
                max_tokens=3500,
                messages=[
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": USER_PROMPT + f"\nNázev souboru: {file_name}"},
                            {"type": "image_url", "image_url": {"url": data_url, "detail": detail}},
                        ],
                    },
                ],
            )
            content = response.choices[0].message.content
            return extract_json_from_text(content), size, ""
        except Exception as e:
            last_error = str(e)
            time.sleep(1.5 * (attempt + 1))
    return None, size if 'size' in locals() else None, last_error


def format_excel(writer):
    wb = writer.book
    yellow = PatternFill("solid", fgColor="FFF2CC")
    red = PatternFill("solid", fgColor="FFC7CE")
    green = PatternFill("solid", fgColor="C6EFCE")
    header_fill = PatternFill("solid", fgColor="D9EAF7")
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        for cell in ws[1]:
            cell.fill = header_fill
            cell.font = Font(bold=True)
            cell.alignment = Alignment(horizontal="center")
        for col in ws.columns:
            max_len = max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 2, 10), 60)
    if "data" in wb.sheetnames:
        ws = wb["data"]
        headers = [c.value for c in ws[1]]
        idx = {name: i + 1 for i, name in enumerate(headers)}
        for r in range(2, ws.max_row + 1):
            status = ws.cell(r, idx.get("kontrola", 1)).value if "kontrola" in idx else ""
            if status == "ZKONTROLOVAT":
                for c in range(1, ws.max_column + 1):
                    ws.cell(r, c).fill = yellow
                if "kontrola" in idx:
                    ws.cell(r, idx["kontrola"]).fill = red
                    ws.cell(r, idx["kontrola"]).font = Font(bold=True)
            elif status == "OK" and "kontrola" in idx:
                ws.cell(r, idx["kontrola"]).fill = green


st.sidebar.header("Azure OpenAI")
endpoint = st.sidebar.text_input("Azure OpenAI endpoint", placeholder="https://...openai.azure.com/")
api_key = st.sidebar.text_input("Azure OpenAI API key", type="password")
deployment = st.sidebar.text_input("Deployment name", placeholder="např. gpt-4o nebo gpt-4o-mini")
api_version = st.sidebar.text_input("API version", value="2024-10-21")

st.sidebar.header("Zpracování")
detail = st.sidebar.selectbox("Detail obrázku", ["high", "low", "auto"], index=0)
max_side = st.sidebar.slider("Max. delší strana obrázku", 1000, 2600, 1800, 100)
limit = st.sidebar.number_input("Limit souborů pro test", min_value=0, value=0, help="0 = bez limitu")

uploaded = st.file_uploader("Nahraj ZIP s fotkami nebo jednotlivé obrázky", type=["zip", "jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff"], accept_multiple_files=True)

st.info("Doporučení: Nejdřív otestuj 1–3 fotky. Až bude výstup dobrý, pusť celý ZIP se 180 fotkami.")

if not uploaded:
    st.stop()

files = iter_uploaded_files(uploaded)
if limit and limit > 0:
    files = files[:int(limit)]
st.write(f"Nalezeno souborů: **{len(files)}**")

if st.button("Spustit Azure Vision extrakci", type="primary"):
    if not endpoint or not api_key or not deployment:
        st.error("Vyplň endpoint, API key a deployment name.")
        st.stop()

    client = AzureOpenAI(api_key=api_key, azure_endpoint=endpoint.rstrip('/'), api_version=api_version)
    all_rows = []
    errors = []
    progress = st.progress(0)
    status = st.empty()

    for i, (fname, data) in enumerate(files):
        status.write(f"Zpracovávám {i+1}/{len(files)}: {fname}")
        result, image_size, err = analyze_image(client, deployment, api_version, data, fname, max_side, detail)
        if err:
            errors.append({"soubor": fname, "chyba": err})
            all_rows.append({"soubor": fname, "kontrola": "ZKONTROLOVAT", "duvod_kontroly": f"API/JSON chyba: {err}"})
            progress.progress((i + 1) / len(files))
            continue

        datum = str(result.get("datum", "")).strip()
        smena = str(result.get("smena", "")).strip().upper()
        zona = str(result.get("zona", "")).strip().upper()
        doc_conf = str(result.get("document_confidence", "")).strip().lower()
        rows = result.get("rows", []) or []

        for row in rows:
            sap, start, konec, reasons = validate_row(row)
            model_needs_review = bool(row.get("needs_review", False))
            status_row = "ZKONTROLOVAT" if reasons or model_needs_review else "OK"
            all_rows.append({
                "soubor": fname,
                "datum": datum,
                "smena": smena,
                "zona": zona,
                "radek": row.get("radek", ""),
                "zakazka_sap": sap,
                "zakaznik": str(row.get("zakaznik", "")).strip().upper(),
                "balic": str(row.get("balic", "")).strip().upper(),
                "start": start,
                "konec": konec,
                "confidence": row.get("confidence", ""),
                "document_confidence": doc_conf,
                "kontrola": status_row,
                "duvod_kontroly": "; ".join(reasons),
                "model_reason": row.get("reason", ""),
            })
        progress.progress((i + 1) / len(files))

    df = pd.DataFrame(all_rows)
    preferred = ["soubor", "datum", "smena", "zona", "radek", "zakazka_sap", "zakaznik", "balic", "start", "konec", "confidence", "document_confidence", "kontrola", "duvod_kontroly", "model_reason"]
    if not df.empty:
        df = df[[c for c in preferred if c in df.columns] + [c for c in df.columns if c not in preferred]]

    kontrola_count = int((df.get("kontrola", pd.Series(dtype=str)) == "ZKONTROLOVAT").sum()) if not df.empty else 0
    st.warning(f"Řádků ke kontrole: {kontrola_count} z {len(df)}") if kontrola_count else st.success("Žádné řádky nebyly označené ke kontrole.")
    st.dataframe(df, use_container_width=True, height=450)

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="data", index=False)
        if not df.empty and "kontrola" in df.columns:
            df[df["kontrola"] == "ZKONTROLOVAT"].to_excel(writer, sheet_name="ke_kontrole", index=False)
        pd.DataFrame(errors).to_excel(writer, sheet_name="chyby_api", index=False)
        pd.DataFrame([{
            "azure_endpoint": endpoint,
            "deployment": deployment,
            "api_version": api_version,
            "pocet_souboru": len(files),
            "pocet_radku": len(df),
            "radku_ke_kontrole": kontrola_count,
            "validace_sap": "přesně 10 číslic",
        }]).to_excel(writer, sheet_name="info", index=False)
        format_excel(writer)
    output.seek(0)

    st.download_button(
        "Stáhnout XLSX",
        output,
        file_name="vykaz_baleni_azure_vision.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )
