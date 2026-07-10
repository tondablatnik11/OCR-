import base64, io, json, re, time, zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import httpx
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from openai import OpenAI
from openpyxl.styles import PatternFill, Font, Alignment
try:
    from json_repair import repair_json
except Exception:
    repair_json = None

APP_VERSION = "v9_fast_client_reuse_reasoning_autobatch"
ALLOWED_DELIVERY_PREFIXES = ("494", "334", "434", "404", "344")
ALLOWED_SMENY = ("MATI", "VEVERKOVÁ")
EXPECTED_ROWS_PER_IMAGE = 23

st.set_page_config(page_title="Výkaz balení → Excel", layout="wide")
st.title("Výkaz balení → Excel přes Azure AI Foundry Responses API")
st.caption(f"{APP_VERSION}: sdílený HTTP klient, nižší reasoning effort pro gpt-5, automatické zpracování dávek")

SYSTEM_PROMPT = """Jsi extrakční systém. Tvůj výstup MUSÍ být pouze jeden validní JSON objekt.
Žádný markdown, žádné komentáře, žádný text před ani za JSONem.
Čti český skladový formulář VÝKAZ BALENÍ. V tabulce je typicky 23 řádků; vrať všechny řádky 1 až 23, pokud nejsou úplně prázdné.
Časy převáděj do HH:MM. Příklady: 13⁵⁰ = 13:50, 14⁰⁵ = 14:05.
SAP zakázka / delivery má vždy přesně 10 číslic a začíná pouze jedním z prefixů: 494, 334, 434, 404, 344. Směna je pouze MATI nebo VEVERKOVÁ. Rok u data je vždy 2026.
Pokud si nejsi jistý, nastav needs_review=true a napiš krátký důvod.
Ve string hodnotách nepoužívej neupravené uvozovky; pokud jsou ve zdroji uvozovky, vynech je.
Podpis TL ignoruj."""

USER_PROMPT = """Vrať pouze validní JSON přesně v tomto tvaru:
{
  "datum": "DD.MM.2026",
  "smena": "MATI nebo VEVERKOVÁ",
  "zona": "",
  "document_confidence": "high",
  "rows": [
    {
      "radek": 1,
      "zakazka_sap": "1234567890",
      "zakaznik": "NAZEV",
      "balic": "",
      "start": "13:50",
      "konec": "14:05",
      "confidence": "medium",
      "needs_review": false,
      "reason": ""
    }
  ]
}

Pravidla:
- Tabulka má typicky 23 řádků. Projdi celou fotografii od řádku 1 do řádku 23; neukončuj extrakci po prvních několika řádcích. Prázdné řádky nevracej, ale pokud obsahují aspoň jeden údaj, vrať je.
- SAP / delivery musí být přesně 10 číslic a musí začínat prefixem 494, 334, 434, 404 nebo 344.
- START a KONEC musí být HH:MM.
- Pokud je údaj nejistý, needs_review=true.
- Směna musí být normalizovaná na MATI nebo VEVERKOVÁ.
- Rok v datumu musí být 2026; pokud je na formuláři jen den a měsíc, doplň rok 2026.
- JSON musí jít zpracovat funkcí json.loads v Pythonu.
- Všechny klíče i textové hodnoty musí být v dvojitých uvozovkách.
- V textových hodnotách nesmí být neescapované dvojité uvozovky.
"""

REPAIR_PROMPT = """Oprav následující text tak, aby z něj byl jeden validní JSON objekt.
Neměň význam hodnot. Vrať jen opravený JSON, bez markdownu a bez komentářů.
Chyby typu chybějící čárka, neescapované uvozovky nebo trailing comma oprav.
Text k opravě:
"""

def iter_files(uploaded):
    out=[]
    for up in uploaded:
        data=up.read(); name=up.name
        if name.lower().endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for info in z.infolist():
                    if info.filename.lower().endswith(('.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff')):
                        out.append((Path(info.filename).name,z.read(info)))
        elif name.lower().endswith(('.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff')):
            out.append((Path(name).name,data))
    return out

def img_data_url(b, max_side=2200, quality=90):
    im=Image.open(io.BytesIO(b)); im=ImageOps.exif_transpose(im).convert('RGB')
    w,h=im.size; scale=min(1.0, max_side/max(w,h))
    if scale<1: im=im.resize((int(w*scale), int(h*scale)))
    buf=io.BytesIO(); im.save(buf, format='JPEG', quality=quality, optimize=True)
    return 'data:image/jpeg;base64,'+base64.b64encode(buf.getvalue()).decode()

def response_text(resp):
    if getattr(resp,'output_text',None): return resp.output_text
    parts=[]
    for item in getattr(resp,'output',[]) or []:
        for c in getattr(item,'content',[]) or []:
            t=getattr(c,'text',None)
            if t: parts.append(t)
    return '\n'.join(parts)

def extract_json_candidate(txt):
    txt=(txt or '').strip()
    txt=re.sub(r'^```(?:json)?', '', txt).strip()
    txt=re.sub(r'```$', '', txt).strip()
    a,b=txt.find('{'),txt.rfind('}')
    if a<0 or b<=a:
        raise ValueError('Odpověď neobsahuje JSON objekt. Začátek odpovědi: '+txt[:500])
    return txt[a:b+1]

def parse_json_robust(txt):
    candidate=extract_json_candidate(txt)
    try:
        return json.loads(candidate), 'json.loads OK'
    except Exception as first_error:
        if repair_json is not None:
            try:
                repaired=repair_json(candidate)
                return json.loads(repaired), 'opraveno přes json-repair'
            except Exception as repair_error:
                raise ValueError(f'JSON parse selhal: {first_error}; json-repair selhal: {repair_error}. Ukázka: {candidate[:1200]}')
        raise ValueError(f'JSON není validní a json-repair není nainstalovaný: {first_error}. Ukázka: {candidate[:1200]}')

def parse_with_model_repair(client, model, raw_text, reasoning_effort=None):
    # 1) local parse/repair (rychlé, bez API volání)
    try:
        return parse_json_robust(raw_text)
    except Exception as local_error:
        # 2) model-assisted repair, jen pokud lokální oprava selže
        kwargs = dict(
            model=model,
            input=[{"role":"user","content":[{"type":"input_text","text":REPAIR_PROMPT + "\n" + raw_text[:12000]}]}],
            max_output_tokens=5000,
        )
        if reasoning_effort:
            kwargs["reasoning"] = {"effort": reasoning_effort}
        repair_resp = client.responses.create(**kwargs)
        repaired_text=response_text(repair_resp)
        parsed, method=parse_json_robust(repaired_text)
        return parsed, 'opraveno druhým voláním modelu po chybě: ' + str(local_error)[:200]

def norm_time(v):
    s=str(v or '').strip().replace('O','0').replace('o','0')
    s=s.replace('.',':').replace(',',':').replace(';',':')
    s=re.sub(r'[^0-9:]','',s)
    if ':' in s:
        p=[x for x in s.split(':') if x]
        if len(p)>=2 and p[0].isdigit() and p[1].isdigit(): return f'{int(p[0][-2:]):02d}:{int(p[1][:2]):02d}'
    d=re.sub(r'\D','',s)
    if len(d)==3: return f'0{d[0]}:{d[1:]}'
    if len(d)>=4: return f'{d[-4:-2]}:{d[-2:]}'
    return s

def valid_time(t):
    if not re.match(r'^\d{2}:\d{2}$', str(t)): return False
    h,m=map(int,str(t).split(':')); return 0<=h<=23 and 0<=m<=59

def mins(t):
    if not valid_time(t): return None
    h,m=map(int,t.split(':')); return h*60+m


def normalize_smena(v):
    s=str(v or '').strip().upper()
    s=s.replace('Á','A').replace('É','E').replace('Í','I').replace('Ý','Y').replace('Ě','E').replace('Š','S').replace('Č','C').replace('Ř','R').replace('Ž','Z').replace('Ů','U').replace('Ú','U')
    if 'VEVER' in s:
        return 'VEVERKOVÁ'
    if 'MAT' in s:
        return 'MATI'
    return str(v or '').strip().upper()

def normalize_date_2026(v):
    s=str(v or '').strip()
    s=s.replace('/', '.').replace('-', '.')
    nums=re.findall(r'\d+', s)
    if not nums:
        return s
    # If model returns YYYY.MM.DD
    if len(nums)>=3 and len(nums[0])==4:
        return f"{int(nums[2]):02d}.{int(nums[1]):02d}.2026"
    # DD.MM.YY or DD.MM.YYYY or DD.MM
    if len(nums)>=2:
        d=int(nums[0]); m=int(nums[1])
        return f"{d:02d}.{m:02d}.2026"
    return s

def validate_header(datum, smena):
    reasons=[]
    nd=normalize_date_2026(datum)
    ns=normalize_smena(smena)
    if ns not in ALLOWED_SMENY:
        reasons.append('směna musí být MATI nebo VEVERKOVÁ')
    if not re.match(r'^\d{2}\.\d{2}\.2026$', nd):
        reasons.append('datum musí být ve formátu DD.MM.2026 a rok musí být 2026')
    return nd, ns, reasons

def validate(row):
    reasons=[]
    sap=re.sub(r'\D','',str(row.get('zakazka_sap','')))
    start=norm_time(row.get('start','')); konec=norm_time(row.get('konec',''))
    if not re.match(r'^\d{10}$', sap): reasons.append('SAP číslo musí mít přesně 10 číslic')
    elif not sap.startswith(ALLOWED_DELIVERY_PREFIXES): reasons.append('SAP/delivery musí začínat 494, 334, 434, 404 nebo 344')
    if not str(row.get('zakaznik','')).strip(): reasons.append('chybí zákazník')
    if not valid_time(start): reasons.append('START není ve formátu HH:MM')
    if not valid_time(konec): reasons.append('KONEC není ve formátu HH:MM')
    sm,km=mins(start),mins(konec)
    if sm is not None and km is not None and km<sm: reasons.append('KONEC je dříve než START')
    if str(row.get('confidence','')).lower()=='low': reasons.append('model označil řádek jako low confidence')
    if row.get('needs_review') and str(row.get('reason','')).strip(): reasons.append(str(row.get('reason')).strip())
    return sap,start,konec,sorted(set(reasons))

def analyze(client, model, fname, b, detail, max_side, max_output_tokens, reasoning_effort):
    url=img_data_url(b, max_side=max_side)
    kwargs = dict(
        model=model,
        input=[
            {"role":"system","content":[{"type":"input_text","text":SYSTEM_PROMPT}]},
            {"role":"user","content":[
                {"type":"input_text","text":USER_PROMPT+f"\nSoubor: {fname}"},
                {"type":"input_image","image_url":url,"detail":detail}
            ]}
        ],
        max_output_tokens=max_output_tokens,
    )
    if reasoning_effort:
        kwargs["reasoning"] = {"effort": reasoning_effort}
    resp=client.responses.create(**kwargs)
    raw=response_text(resp)
    parsed, method=parse_with_model_repair(client, model, raw, reasoning_effort=reasoning_effort)
    return parsed, raw, method

def format_excel(writer):
    wb=writer.book; yellow=PatternFill('solid',fgColor='FFF2CC'); red=PatternFill('solid',fgColor='FFC7CE'); green=PatternFill('solid',fgColor='C6EFCE'); header=PatternFill('solid',fgColor='D9EAF7')
    for ws in wb.worksheets:
        ws.freeze_panes='A2'
        for c in ws[1]: c.fill=header; c.font=Font(bold=True); c.alignment=Alignment(horizontal='center')
        for col in ws.columns:
            ml=max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width=min(max(ml+2,10),80)
    if 'data' in wb.sheetnames:
        ws=wb['data']; heads=[c.value for c in ws[1]]; idx={h:i+1 for i,h in enumerate(heads)}
        if 'kontrola' in idx:
            for r in range(2,ws.max_row+1):
                status=ws.cell(r,idx['kontrola']).value
                if status=='ZKONTROLOVAT':
                    for c in range(1,ws.max_column+1): ws.cell(r,c).fill=yellow
                    ws.cell(r,idx['kontrola']).fill=red
                elif status=='OK': ws.cell(r,idx['kontrola']).fill=green

@st.cache_resource(show_spinner=False)
def get_client(endpoint: str, api_key: str, max_workers: int):
    """
    Jeden sdílený OpenAI klient s vlastním connection poolem (keep-alive),
    znovupoužitý pro všechny requesty a všechna vlákna v rámci session.
    Dřív se pro KAŽDÝ obrázek vytvářel úplně nový klient/HTTP spojení (nové TLS
    handshake atd.), což při paralelním zpracování zbytečně brzdilo propustnost.
    """
    http_client = httpx.Client(
        limits=httpx.Limits(
            max_connections=max(10, max_workers * 3),
            max_keepalive_connections=max(10, max_workers * 3),
        ),
        timeout=httpx.Timeout(180.0, connect=15.0),
    )
    return OpenAI(base_url=endpoint.rstrip('/'), api_key=api_key, http_client=http_client)

st.sidebar.header('Azure AI Foundry / OpenAI v1')
endpoint=st.sidebar.text_input('Endpoint / base_url', placeholder='https://...services.ai.azure.com/openai/v1')
api_key=st.sidebar.text_input('API key', type='password')
model=st.sidebar.text_input('Deployment / model name', value='gpt-5-mini')
st.sidebar.caption('U tohoto endpointu se API version ani temperature nezadává.')

st.sidebar.header('Rychlost / výkon')
detail=st.sidebar.selectbox('Detail obrázku', ['high','auto','low'], index=0, help='"low" je výrazně rychlejší a levnější, ale model vidí obrázek v menším rozlišení – riziko horší přesnosti u malého písma.')
max_side=st.sidebar.slider('Max. delší strana obrázku', 1200, 3000, 2200, 100, help='Menší hodnota = menší payload = rychlejší nahrání a zpracování obrázku.')
max_workers=st.sidebar.slider('Paralelní zpracování - počet souběžných fotek', 1, 20, 6, help='Vyšší hodnota zrychlí běh. Díky sdílenému HTTP klientu s keep-alive teď lze bezpečně jít výš než dřív; sleduj ale rate limit v Azure.')
default_is_gpt5 = ('gpt-5' in model.lower()) or ('gpt5' in model.lower())
supports_reasoning = st.sidebar.checkbox('Model podporuje "reasoning effort" (gpt-5 řada)', value=default_is_gpt5, help='gpt-5 modely defaultně "přemýšlí" i u jednoduché extrakce, což stojí čas i tokeny navíc. Pro tuto úlohu to obvykle není potřeba.')
reasoning_effort=None
if supports_reasoning:
    reasoning_effort = st.sidebar.selectbox('Reasoning effort', ['minimal','low','medium','high'], index=0, help='Nižší effort = citelně rychlejší a levnější odpověď. Pro strukturovanou extrakci z formuláře obvykle stačí "minimal".')
max_output_tokens = st.sidebar.number_input('Max. output tokenů', min_value=1000, max_value=16000, value=6000, step=500, help='Když je limit moc nízký, model odpověď utne uprostřed JSONu → to vyvolá pomalé druhé "opravné" volání API. Vyšší limit tomu předchází.')

st.sidebar.header('Dávkování')
limit=st.sidebar.number_input('Limit souborů pro test', min_value=0, value=1)
batch_size=st.sidebar.slider('Velikost dávky (jen pro ruční režim)', 1, 50, 10, help='Používá se pouze pokud je vypnuté "automatické zpracování všeho".')
auto_continue = st.sidebar.checkbox('Zpracovat všechny zbývající soubory najednou', value=True, help='Zapnuto (doporučeno): jedno kliknutí na "Zpracovat další dávku" zpracuje rovnou všechno, co zbývá, bez dalšího proklikávání – s živým progresem. Vypni, pokud chceš dělat pauzy po menších dávkách a stahovat průběžný XLSX mezi nimi.')
show_raw=st.sidebar.checkbox('Uložit raw odpověď modelu do Excelu', value=False)

st.write(f"**Verze aplikace:** `{APP_VERSION}`")
st.info('Zpracování běží po dávkách. S "automatickým zpracováním" (viz sidebar) se jedním kliknutím zpracují všechny zbývající soubory najednou; jinak se zpracovává dávka po dávce s možností stáhnout průběžný XLSX mezi nimi.')


def build_excel_bytes(df, errors, raw_rows, meta):
    out=io.BytesIO()
    with pd.ExcelWriter(out, engine='openpyxl') as writer:
        df.to_excel(writer, sheet_name='data', index=False)
        if not df.empty and 'kontrola' in df:
            df[df['kontrola']=='ZKONTROLOVAT'].to_excel(writer, sheet_name='ke_kontrole', index=False)
        pd.DataFrame(errors).to_excel(writer, sheet_name='chyby_api', index=False)
        if raw_rows:
            pd.DataFrame(raw_rows).to_excel(writer, sheet_name='raw_model_response', index=False)
        pd.DataFrame([meta]).to_excel(writer, sheet_name='info', index=False)
        format_excel(writer)
    out.seek(0)
    return out

def rows_to_df(rows):
    df=pd.DataFrame(rows)
    preferred=['soubor','datum','smena','zona','radek','zakazka_sap','zakaznik','balic','start','konec','confidence','document_confidence','kontrola','duvod_kontroly','model_reason','parse_method']
    if not df.empty:
        df=df[[c for c in preferred if c in df.columns]+[c for c in df.columns if c not in preferred]]
        if 'soubor' in df.columns and 'radek' in df.columns:
            df=df.sort_values(['soubor','radek'], kind='stable')
    return df

def format_duration(seconds):
    seconds=max(0, int(seconds or 0))
    h=seconds//3600
    m=(seconds%3600)//60
    s=seconds%60
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"

def process_one_file(item, client, model, detail, max_side, show_raw, max_output_tokens, reasoning_effort):
    fname, b = item
    local_rows=[]; local_errors=[]; local_raw=[]
    try:
        result, raw, method = analyze(client, model, fname, b, detail, max_side, max_output_tokens, reasoning_effort)
        if show_raw:
            local_raw.append({'soubor': fname, 'parse_method': method, 'raw_response': raw})
        datum_norm, smena_norm, header_reasons = validate_header(result.get('datum',''), result.get('smena',''))
        extracted_rows = result.get('rows',[]) or []
        if len(extracted_rows) < EXPECTED_ROWS_PER_IMAGE:
            header_reasons.append(f'model vrátil pouze {len(extracted_rows)} řádků z očekávaných 23; zkontrolovat chybějící řádky')
        for row in extracted_rows:
            sap,start,konec,reasons=validate(row)
            reasons = sorted(set(list(reasons) + list(header_reasons)))
            local_rows.append({
                'soubor':fname,'datum':datum_norm,'smena':smena_norm,'zona':str(result.get('zona','')).strip().upper(),
                'radek':row.get('radek',''),'zakazka_sap':sap,'zakaznik':str(row.get('zakaznik','')).strip().upper(),'balic':str(row.get('balic','')).strip().upper(),'start':start,'konec':konec,
                'confidence':row.get('confidence',''),'document_confidence':result.get('document_confidence',''),
                'kontrola':'ZKONTROLOVAT' if reasons or row.get('needs_review') else 'OK','duvod_kontroly':'; '.join(reasons),'model_reason':row.get('reason',''), 'parse_method': method
            })
    except Exception as e:
        local_errors.append({'soubor':fname,'chyba':str(e)})
        local_rows.append({'soubor':fname,'kontrola':'ZKONTROLOVAT','duvod_kontroly':'API/JSON chyba: '+str(e)})
    return fname, local_rows, local_errors, local_raw

uploads=st.file_uploader('Nahraj ZIP nebo obrázky', type=['zip','jpg','jpeg','png','webp','bmp','tif','tiff'], accept_multiple_files=True)

# Initialize containers in session state
for key, default in {
    'job_files': [],
    'job_rows': [],
    'job_errors': [],
    'job_raw_rows': [],
    'job_index': 0,
    'job_started_at': None,
    'job_endpoint': '',
    'job_model': '',
    'job_done': False,
}.items():
    if key not in st.session_state:
        st.session_state[key]=default

if uploads:
    candidate_files=iter_files(uploads)
    if limit and limit>0:
        candidate_files=candidate_files[:int(limit)]
    st.write(f'Nahráno / nalezeno souborů: **{len(candidate_files)}**')
else:
    candidate_files=[]

col_a, col_b, col_c = st.columns(3)
with col_a:
    start_job = st.button('Nový běh / resetovat a připravit soubory', type='primary')
with col_b:
    process_batch_btn = st.button('Zpracovat další dávku' if not auto_continue else 'Zpracovat vše')
with col_c:
    reset_btn = st.button('Vymazat průběžné výsledky')

if reset_btn:
    for key in ['job_files','job_rows','job_errors','job_raw_rows']:
        st.session_state[key]=[]
    st.session_state.job_index=0
    st.session_state.job_started_at=None
    st.session_state.job_done=False
    st.success('Průběžné výsledky byly vymazány.')

if start_job:
    if not candidate_files:
        st.error('Nejdřív nahraj ZIP nebo obrázky.')
        st.stop()
    if not endpoint or not api_key or not model:
        st.error('Vyplň endpoint, API key a deployment/model name.')
        st.stop()
    st.session_state.job_files=candidate_files
    st.session_state.job_rows=[]
    st.session_state.job_errors=[]
    st.session_state.job_raw_rows=[]
    st.session_state.job_index=0
    st.session_state.job_started_at=time.time()
    st.session_state.job_endpoint=endpoint
    st.session_state.job_model=model
    st.session_state.job_done=False
    st.success(f'Běh připraven: {len(candidate_files)} souborů. Klikni na „{"Zpracovat vše" if auto_continue else "Zpracovat další dávku"}“.')

# Display current progress and partial download
files=st.session_state.job_files
total=len(files)
completed=st.session_state.job_index
if total:
    elapsed=(time.time() - st.session_state.job_started_at) if st.session_state.job_started_at else 0
    avg=elapsed/completed if completed else None
    remaining=(total-completed)*avg if avg else None
    st.progress(completed/max(1,total))
    st.write(f"**Hotovo souborů:** {completed}/{total}  |  **Uplynulo:** {format_duration(elapsed)}  |  **Odhad zbývá:** {format_duration(remaining) if remaining is not None else 'počítám po první dokončené dávce'}")

    partial_df=rows_to_df(st.session_state.job_rows)
    if not partial_df.empty:
        review=int((partial_df.get('kontrola', pd.Series(dtype=str))=='ZKONTROLOVAT').sum()) if 'kontrola' in partial_df else 0
        st.write(f"**Průběžně vytěženo řádků:** {len(partial_df)} | **Ke kontrole:** {review}")
        st.dataframe(partial_df.tail(50), use_container_width=True, height=330)
        meta={'app_version': APP_VERSION, 'model': st.session_state.job_model, 'endpoint': st.session_state.job_endpoint, 'pocet_souboru': total, 'zpracovano_souboru': completed, 'radku': len(partial_df), 'radku_ke_kontrole': review, 'elapsed': format_duration(elapsed), 'status': 'partial' if completed < total else 'complete'}
        xlsx=build_excel_bytes(partial_df, st.session_state.job_errors, st.session_state.job_raw_rows, meta)
        st.download_button('Stáhnout průběžný XLSX', xlsx, file_name='vykaz_baleni_prubezny.xlsx', mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')

if process_batch_btn:
    if not endpoint or not api_key or not model:
        st.error('Vyplň endpoint, API key a deployment/model name.')
        st.stop()
    if not st.session_state.job_files:
        st.error('Nejdřív klikni na „Nový běh / resetovat a připravit soubory“.')
        st.stop()
    if st.session_state.job_started_at is None:
        st.session_state.job_started_at=time.time()

    start_idx=st.session_state.job_index
    # Pokud je zapnuté automatické zpracování, vezmeme rovnou VŠECHNY zbývající
    # soubory najednou - paralelismus je i tak omezený hodnotou max_workers,
    # takže to jen odstraní nutnost opakovaně klikat na tlačítko po každé dávce.
    end_idx = total if auto_continue else min(start_idx+int(batch_size), len(st.session_state.job_files))
    chunk = st.session_state.job_files[start_idx:end_idx]
    if not chunk:
        st.success('Všechny soubory už jsou zpracované.')
        st.session_state.job_done=True
        st.stop()

    client = get_client(endpoint, api_key, int(max_workers))

    prog=st.progress(start_idx/max(1,total))
    status=st.empty()
    batch_started=time.time()
    status.write(f'Zpracovávám {start_idx+1} až {end_idx} z {total}; paralelně: {max_workers}')

    with ThreadPoolExecutor(max_workers=int(max_workers)) as executor:
        future_map={
            executor.submit(process_one_file, item, client, model, detail, max_side, show_raw, int(max_output_tokens), reasoning_effort): item[0]
            for item in chunk
        }
        for fut in as_completed(future_map):
            fname=future_map[fut]
            try:
                _, r, e, rr = fut.result()
                st.session_state.job_rows.extend(r)
                st.session_state.job_errors.extend(e)
                st.session_state.job_raw_rows.extend(rr)
            except Exception as e:
                st.session_state.job_errors.append({'soubor': fname, 'chyba': str(e)})
                st.session_state.job_rows.append({'soubor': fname, 'kontrola': 'ZKONTROLOVAT', 'duvod_kontroly': 'Neočekávaná chyba threadu: '+str(e)})

            st.session_state.job_index += 1
            done=st.session_state.job_index
            elapsed=time.time()-st.session_state.job_started_at
            avg=elapsed/max(1,done)
            remain=(total-done)*avg
            prog.progress(done/max(1,total))
            status.write(f'Hotovo {done}/{total}. Uplynulo: {format_duration(elapsed)}. Odhad zbývá: {format_duration(remain)}. Poslední: {fname}')

    if st.session_state.job_index >= total:
        st.session_state.job_done=True
        st.success('Hotovo: zpracovány všechny soubory. Níže stáhni finální XLSX.')
    else:
        st.warning('Dávka hotová. Můžeš stáhnout průběžný XLSX nebo pokračovat další dávkou.')
    st.rerun()
