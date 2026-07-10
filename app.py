
import io
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from openpyxl.styles import PatternFill, Font, Alignment

st.set_page_config(page_title="Výkaz balení OCR", layout="wide")
st.title("Výkaz balení → Excel")
st.caption("Dávkové zpracování fotografií formuláře. SAP zakázka je validovaná jako přesně 10 číslic.")

# -----------------------------
# OCR engines
# -----------------------------
@st.cache_resource(show_spinner="Načítám EasyOCR model...")
def load_easyocr(langs, gpu):
    import easyocr
    return easyocr.Reader(langs, gpu=gpu)

@st.cache_resource(show_spinner="Načítám PaddleOCR model...")
def load_paddle(lang, use_gpu):
    try:
        from paddleocr import PaddleOCR
    except ModuleNotFoundError:
        st.error(
            "PaddleOCR není nainstalovaný. Na Streamlit Cloud použij EasyOCR, "
            "nebo lokálně nainstaluj paddleocr + paddlepaddle."
        )
        st.stop()
    try:
        return PaddleOCR(use_angle_cls=True, lang=lang, use_gpu=use_gpu, show_log=False)
    except TypeError:
        return PaddleOCR(use_angle_cls=True, lang=lang, use_gpu=use_gpu)

# -----------------------------
# Image helpers
# -----------------------------
def pil_to_cv(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("RGB"))
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

def cv_to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

def order_points(pts):
    rect = np.zeros((4, 2), dtype="float32")
    s = pts.sum(axis=1)
    rect[0] = pts[np.argmin(s)]
    rect[2] = pts[np.argmax(s)]
    diff = np.diff(pts, axis=1)
    rect[1] = pts[np.argmin(diff)]
    rect[3] = pts[np.argmax(diff)]
    return rect

def four_point_transform(image, pts, out_w=1400, out_h=2000):
    rect = order_points(pts)
    dst = np.array([[0, 0], [out_w - 1, 0], [out_w - 1, out_h - 1], [0, out_h - 1]], dtype="float32")
    M = cv2.getPerspectiveTransform(rect, dst)
    return cv2.warpPerspective(image, M, (out_w, out_h))

def auto_warp_document(img_bgr):
    orig = img_bgr.copy()
    h, w = img_bgr.shape[:2]
    scale = 1000.0 / max(h, w)
    small = cv2.resize(img_bgr, (int(w * scale), int(h * scale)))
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    edges = cv2.dilate(edges, None, iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)[:10]
    for c in contours:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(approx) == 4 and cv2.contourArea(approx) > 0.25 * small.shape[0] * small.shape[1]:
            pts = approx.reshape(4, 2).astype("float32") / scale
            return four_point_transform(orig, pts)
    return cv2.resize(orig, (1400, 2000))

def abs_box(norm_box, w, h):
    x1, y1, x2, y2 = norm_box
    return int(x1*w), int(y1*h), int(x2*w), int(y2*h)

def crop_norm(img, box, pad=0):
    h, w = img.shape[:2]
    x1, y1, x2, y2 = abs_box(box, w, h)
    x1 = max(0, x1-pad); y1 = max(0, y1-pad)
    x2 = min(w, x2+pad); y2 = min(h, y2+pad)
    return img[y1:y2, x1:x2]

def prep_cell(cell_bgr, upscale=2):
    if cell_bgr.size == 0:
        return cell_bgr
    gray = cv2.cvtColor(cell_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    gray = cv2.bilateralFilter(gray, 5, 50, 50)
    gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

# -----------------------------
# OCR helpers
# -----------------------------
def ocr_easy(reader, image_bgr, allowlist=None):
    if image_bgr.size == 0:
        return "", 0.0
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    kwargs = dict(detail=1, paragraph=False)
    if allowlist:
        kwargs["allowlist"] = allowlist
    try:
        result = reader.readtext(rgb, **kwargs)
    except Exception:
        result = []
    if not result:
        return "", 0.0
    texts = [r[1] for r in result]
    confs = [float(r[2]) for r in result]
    return " ".join(texts).strip(), float(np.mean(confs))

def ocr_paddle(reader, image_bgr, allowlist=None):
    if image_bgr.size == 0:
        return "", 0.0
    try:
        result = reader.ocr(image_bgr, cls=True)
    except Exception:
        result = None
    if not result or not result[0]:
        return "", 0.0
    texts, confs = [], []
    for item in result[0]:
        texts.append(item[1][0])
        confs.append(float(item[1][1]))
    txt = " ".join(texts).strip()
    if allowlist:
        txt = "".join(ch for ch in txt if ch in allowlist or ch.isspace())
    return txt, float(np.mean(confs)) if confs else 0.0

def norm_time(txt):
    s = str(txt).strip()
    s = s.replace("O", "0").replace("o", "0")
    s = s.replace(".", ":").replace(";", ":").replace(",", ":")
    s = re.sub(r"[^0-9:]", "", s)
    if ":" in s:
        parts = [p for p in s.split(":") if p]
        if len(parts) >= 2:
            hh, mm = parts[0][-2:], parts[1][:2]
            if hh.isdigit() and mm.isdigit():
                return f"{int(hh):02d}:{int(mm):02d}"
    digits = re.sub(r"\D", "", s)
    if len(digits) == 3:
        return f"0{digits[0]}:{digits[1:]}"
    if len(digits) >= 4:
        return f"{digits[-4:-2]}:{digits[-2:]}"
    return s

def clean_sap(txt):
    s = str(txt).upper()
    trans = str.maketrans({"O":"0", "I":"1", "L":"1", "S":"5", "B":"8", "G":"6", "Z":"2"})
    s = s.translate(trans)
    return re.sub(r"\D", "", s)

def clean_word(txt):
    s = str(txt).strip().upper()
    s = re.sub(r"[^A-ZÁ-Ž0-9 /._-]", "", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()

def is_valid_time(value):
    if not isinstance(value, str) or not re.match(r"^\d{2}:\d{2}$", value):
        return False
    hh, mm = map(int, value.split(":"))
    return 0 <= hh <= 23 and 0 <= mm <= 59

def minutes(value):
    if not is_valid_time(value):
        return None
    hh, mm = map(int, value.split(":"))
    return hh * 60 + mm

def evaluate_row(row, cell_conf, min_cell_conf, min_row_conf):
    reasons = []
    suspect_cells = []

    # ZMĚNA: SAP zakázka musí mít přesně 10 číslic.
    if row.get("zakazka"):
        if not re.match(r"^\d{10}$", str(row["zakazka"])):
            reasons.append("SAP číslo musí mít přesně 10 číslic")
            suspect_cells.append("zakazka")
    else:
        reasons.append("chybí SAP číslo")
        suspect_cells.append("zakazka")

    if not row.get("zakaznik"):
        reasons.append("chybí zákazník")
        suspect_cells.append("zakaznik")

    if row.get("start") and not is_valid_time(row["start"]):
        reasons.append("neplatný formát času START")
        suspect_cells.append("start")
    elif not row.get("start"):
        reasons.append("chybí START")
        suspect_cells.append("start")

    if row.get("konec") and not is_valid_time(row["konec"]):
        reasons.append("neplatný formát času KONEC")
        suspect_cells.append("konec")
    elif not row.get("konec"):
        reasons.append("chybí KONEC")
        suspect_cells.append("konec")

    st_min = minutes(row.get("start", ""))
    en_min = minutes(row.get("konec", ""))
    if st_min is not None and en_min is not None and en_min < st_min:
        reasons.append("KONEC je dříve než START")
        suspect_cells.extend(["start", "konec"])

    for c in ["zakazka", "zakaznik", "balic", "start", "konec"]:
        conf = cell_conf.get(c, 0.0)
        if row.get(c, "") and conf < min_cell_conf:
            reasons.append(f"nízká jistota OCR ve sloupci {c}: {conf:.2f}")
            suspect_cells.append(c)

    row_conf = row.get("ocr_confidence", 0.0)
    if row_conf < min_row_conf:
        reasons.append(f"nízká celková jistota řádku: {row_conf:.2f}")

    suspect_cells = sorted(set(suspect_cells))
    if not reasons:
        return "OK", "", ""
    return "ZKONTROLOVAT", "; ".join(reasons), ",".join(suspect_cells)

# -----------------------------
# Extraction
# -----------------------------
def extract_form(img_bgr, ocr_func, settings):
    warped = auto_warp_document(img_bgr) if settings["auto_warp"] else cv2.resize(img_bgr, (1400, 2000))

    header = {}
    for key, box in {"datum": settings["datum_box"], "smena": settings["smena_box"], "zona": settings["zona_box"]}.items():
        cell = prep_cell(crop_norm(warped, box, pad=6), settings["upscale"])
        txt, _ = ocr_func(cell, None)
        header[key] = clean_word(txt)

    t_left, t_top, t_right, t_bottom = settings["table_box"]
    col_rel = settings["col_rel"]
    data_top = settings["data_top"]
    rows = settings["rows"]
    row_h = (t_bottom - data_top) / rows
    cols = ["zakazka", "zakaznik", "balic", "start", "konec", "podpis"]
    extracted = []

    for r in range(rows):
        y1 = data_top + r * row_h
        y2 = data_top + (r + 1) * row_h
        row = {"radek": r + 1}
        cell_conf = {}
        confs = []

        for ci, col in enumerate(cols):
            x1 = t_left + (t_right - t_left) * col_rel[ci]
            x2 = t_left + (t_right - t_left) * col_rel[ci + 1]
            if col == "zakazka":
                x1 += (t_right - t_left) * 0.035
            if col == "podpis" and not settings["read_signature"]:
                row[col] = ""
                cell_conf[col] = 1.0
                continue

            cell = prep_cell(crop_norm(warped, (x1, y1, x2, y2), pad=3), settings["upscale"])
            allow = None
            if col == "zakazka":
                allow = "0123456789OILSBGZ"
            elif col in ["start", "konec"]:
                allow = "0123456789:.,;oO"
            txt, conf = ocr_func(cell, allow)
            cell_conf[col] = round(float(conf), 3)
            confs.append(conf)

            if col == "zakazka":
                txt = clean_sap(txt)
            elif col in ["start", "konec"]:
                txt = norm_time(txt)
            else:
                txt = clean_word(txt)
            row[col] = txt

        row["ocr_confidence"] = round(float(np.mean(confs)), 3) if confs else 0.0
        for col in ["zakazka", "zakaznik", "balic", "start", "konec"]:
            row[f"conf_{col}"] = cell_conf.get(col, 0.0)

        status, duvod, bunky = evaluate_row(row, cell_conf, settings["min_cell_conf"], settings["min_row_conf"])
        row["kontrola"] = status
        row["duvod_kontroly"] = duvod
        row["podezrele_bunky"] = bunky

        if any(row.get(c, "") for c in ["zakazka", "zakaznik", "balic", "start", "konec"]):
            extracted.append(row)

    return warped, header, extracted

def iter_uploaded_files(uploaded):
    files = []
    for up in uploaded:
        name = up.name
        data = up.read()
        if name.lower().endswith(".zip"):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for info in z.infolist():
                    if info.filename.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")):
                        files.append((Path(info.filename).name, z.read(info)))
        elif name.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")):
            files.append((name, data))
    return files

def format_excel(writer):
    wb = writer.book
    red = PatternFill("solid", fgColor="FFC7CE")
    yellow = PatternFill("solid", fgColor="FFF2CC")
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
            ws.column_dimensions[col[0].column_letter].width = min(max(max_len + 2, 10), 50)

    if "data" not in wb.sheetnames:
        return
    ws = wb["data"]
    headers = [c.value for c in ws[1]]
    idx = {name: i + 1 for i, name in enumerate(headers)}
    important = ["zakazka", "zakaznik", "balic", "start", "konec"]
    for row_num in range(2, ws.max_row + 1):
        status = ws.cell(row_num, idx.get("kontrola", 1)).value if "kontrola" in idx else ""
        suspected = ws.cell(row_num, idx.get("podezrele_bunky", 1)).value if "podezrele_bunky" in idx else ""
        suspected_set = set(str(suspected).split(",")) if suspected else set()
        if status == "ZKONTROLOVAT":
            for col_num in range(1, ws.max_column + 1):
                ws.cell(row_num, col_num).fill = yellow
            ws.cell(row_num, idx["kontrola"]).fill = red
        else:
            ws.cell(row_num, idx["kontrola"]).fill = green
        for c in important:
            if c in suspected_set and c in idx:
                ws.cell(row_num, idx[c]).fill = red

# -----------------------------
# UI
# -----------------------------
st.sidebar.header("Nastavení")
backend = st.sidebar.selectbox("OCR engine", ["EasyOCR", "PaddleOCR"], index=0)
st.sidebar.caption("Na Streamlit Cloud doporučuji EasyOCR. PaddleOCR raději lokálně.")
use_gpu = st.sidebar.checkbox("Použít GPU, pokud je dostupné", value=False)
auto_warp = st.sidebar.checkbox("Automaticky narovnat formulář", value=True)
read_signature = st.sidebar.checkbox("Číst sloupec Podpis TL", value=False)
upscale = st.sidebar.slider("Zvětšení buněk před OCR", 1, 4, 2)
min_row_conf = st.sidebar.slider("Minimální jistota celého řádku", 0.0, 1.0, 0.45, 0.05)
min_cell_conf = st.sidebar.slider("Minimální jistota jednotlivé buňky", 0.0, 1.0, 0.35, 0.05)

st.sidebar.subheader("Ladění šablony")
def slider_pair(label, default):
    return st.sidebar.slider(label, 0.0, 1.0, default, 0.005)

table_left = slider_pair("Tabulka vlevo", 0.105)
table_top = slider_pair("Tabulka horní okraj", 0.135)
table_right = slider_pair("Tabulka vpravo", 0.940)
table_bottom = slider_pair("Tabulka dolní okraj", 0.890)
data_top = slider_pair("První datový řádek", 0.178)
rows_count = st.sidebar.number_input("Počet řádků", 1, 40, 23)

settings = {
    "auto_warp": auto_warp,
    "read_signature": read_signature,
    "upscale": upscale,
    "rows": int(rows_count),
    "min_row_conf": min_row_conf,
    "min_cell_conf": min_cell_conf,
    "table_box": (table_left, table_top, table_right, table_bottom),
    "data_top": data_top,
    "col_rel": [0.00, 0.235, 0.500, 0.705, 0.815, 0.905, 1.00],
    "datum_box": (0.535, 0.035, 0.680, 0.075),
    "smena_box": (0.690, 0.035, 0.825, 0.075),
    "zona_box": (0.835, 0.035, 0.970, 0.075),
}

uploaded = st.file_uploader(
    "Nahraj ZIP s fotkami nebo jednotlivé obrázky",
    type=["zip", "jpg", "jpeg", "png", "bmp", "tif", "tiff", "webp"],
    accept_multiple_files=True,
)

if not uploaded:
    st.info("Nahraj ZIP nebo více fotek. Aplikace vytvoří Excel a označí nejisté řádky.")
    st.stop()

files = iter_uploaded_files(uploaded)
st.write(f"Nalezeno souborů: **{len(files)}**")

if st.button("Spustit zpracování", type="primary"):
    if backend == "EasyOCR":
        reader = load_easyocr(["cs", "en"], use_gpu)
        ocr_func = lambda img, allow: ocr_easy(reader, img, allow)
    else:
        reader = load_paddle("en", use_gpu)
        ocr_func = lambda img, allow: ocr_paddle(reader, img, allow)

    all_rows = []
    previews = []
    progress = st.progress(0)
    status_box = st.empty()

    for idx_file, (fname, data) in enumerate(files):
        status_box.write(f"Zpracovávám: {fname}")
        try:
            img = Image.open(io.BytesIO(data))
            img_bgr = pil_to_cv(img)
            warped, header, rows = extract_form(img_bgr, ocr_func, settings)
            for row in rows:
                all_rows.append({
                    "soubor": fname,
                    "datum": header.get("datum", ""),
                    "smena": header.get("smena", ""),
                    "zona": header.get("zona", ""),
                    **row,
                })
            if len(previews) < 3:
                previews.append((fname, cv_to_pil(warped)))
        except Exception as e:
            all_rows.append({"soubor": fname, "kontrola": "ZKONTROLOVAT", "duvod_kontroly": f"CHYBA: {e}"})
        progress.progress((idx_file + 1) / max(1, len(files)))

    df = pd.DataFrame(all_rows)
    preferred_cols = [
        "soubor", "datum", "smena", "zona", "radek", "zakazka", "zakaznik", "balic", "start", "konec", "podpis",
        "kontrola", "duvod_kontroly", "podezrele_bunky", "ocr_confidence",
        "conf_zakazka", "conf_zakaznik", "conf_balic", "conf_start", "conf_konec"
    ]
    df = df[[c for c in preferred_cols if c in df.columns] + [c for c in df.columns if c not in preferred_cols]]

    pocet_kontrola = int((df.get("kontrola", pd.Series(dtype=str)) == "ZKONTROLOVAT").sum()) if not df.empty else 0
    if pocet_kontrola:
        st.warning(f"Řádků ke kontrole: {pocet_kontrola} z {len(df)}")
    else:
        st.success("Žádné řádky nebyly označené ke kontrole.")

    output = io.BytesIO()
    with pd.ExcelWriter(output, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="data", index=False)
        kontrola_df = df[df["kontrola"] == "ZKONTROLOVAT"] if "kontrola" in df else df
        kontrola_df.to_excel(writer, sheet_name="ke_kontrole", index=False)
        meta = pd.DataFrame([{
            "ocr_engine": backend,
            "pocet_souboru": len(files),
            "pocet_radku": len(df),
            "radku_ke_kontrole": pocet_kontrola,
            "validace_sap": "přesně 10 číslic",
            "poznamka": "Žlutý řádek = zkontrolovat. Červená buňka = konkrétní podezřelá hodnota."
        }])
        meta.to_excel(writer, sheet_name="info", index=False)
        format_excel(writer)
    output.seek(0)

    def highlight_uncertain(row):
        if row.get("kontrola") == "ZKONTROLOVAT":
            return ["background-color: #fff2cc"] * len(row)
        return [""] * len(row)

    st.dataframe(df.style.apply(highlight_uncertain, axis=1), use_container_width=True, height=420)
    st.download_button(
        "Stáhnout Excel s označenými nejistými řádky",
        data=output,
        file_name="vykaz_baleni_ocr_sap_10_cislic.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )

    if previews:
        st.subheader("Kontrolní náhled narovnání")
        cols = st.columns(len(previews))
        for col, (fname, im) in zip(cols, previews):
            col.image(im, caption=fname, use_container_width=True)
