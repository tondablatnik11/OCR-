
import base64, io, json, re, time, zipfile
from pathlib import Path
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps
from openai import OpenAI
from openpyxl.styles import PatternFill, Font, Alignment

st.set_page_config(page_title="Výkaz balení → Excel", layout="wide")
st.title("Výkaz balení → Excel přes Azure AI Foundry Responses API")
st.caption("Opravená verze pro gpt-5-mini: bez parametru temperature.")

SYSTEM_PROMPT = """Jsi specialista na čtení českých skladových formulářů z fotografií.
Vytěž formulář VÝKAZ BALENÍ do JSONu. Vrať pouze validní JSON, bez markdownu.
Časy převáděj do HH:MM. Příklady: 13⁵⁰ = 13:50, 14⁰⁵ = 14:05.
SAP zakázka má vždy přesně 10 číslic. Pokud si nejsi jistý, nastav needs_review=true a napiš reason.
Podpis TL ignoruj."""

USER_PROMPT = """Z fotografie vytěž datum, smena, zona a neprázdné řádky tabulky.
Vrať pouze JSON:
{
  "datum": "",
  "smena": "",
  "zona": "",
  "document_confidence": "high|medium|low",
  "rows": [
    {"radek": 1, "zakazka_sap": "", "zakaznik": "", "balic": "", "start": "HH:MM", "konec": "HH:MM", "confidence": "high|medium|low", "needs_review": false, "reason": ""}
  ]
}
Pravidla: SAP přesně 10 číslic; prázdné řádky nevracej; pokud čas/SAP nejde jistě přečíst, needs_review=true."""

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
    if scale<1: im=im.resize((int(w*scale),int(h*scale)))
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

def parse_json(txt):
    txt=(txt or '').strip()
    if txt.startswith('```'):
        txt=re.sub(r'^```(?:json)?','',txt).strip(); txt=re.sub(r'```$','',txt).strip()
    a,b=txt.find('{'),txt.rfind('}')
    if a<0 or b<=a: raise ValueError('Odpověď neobsahuje JSON: '+txt[:300])
    return json.loads(txt[a:b+1])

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

def validate(row):
    reasons=[]
    sap=re.sub(r'\D','',str(row.get('zakazka_sap','')))
    start=norm_time(row.get('start','')); konec=norm_time(row.get('konec',''))
    if not re.match(r'^\d{10}$', sap): reasons.append('SAP číslo musí mít přesně 10 číslic')
    if not str(row.get('zakaznik','')).strip(): reasons.append('chybí zákazník')
    if not valid_time(start): reasons.append('START není ve formátu HH:MM')
    if not valid_time(konec): reasons.append('KONEC není ve formátu HH:MM')
    sm,km=mins(start),mins(konec)
    if sm is not None and km is not None and km<sm: reasons.append('KONEC je dříve než START')
    if str(row.get('confidence','')).lower()=='low': reasons.append('model označil řádek jako low confidence')
    if row.get('needs_review') and str(row.get('reason','')).strip(): reasons.append(str(row.get('reason')).strip())
    return sap,start,konec,sorted(set(reasons))

def analyze(client, model, fname, b, detail, max_side):
    url=img_data_url(b, max_side=max_side)
    resp=client.responses.create(
        model=model,
        input=[
            {"role":"system","content":[{"type":"input_text","text":SYSTEM_PROMPT}]},
            {"role":"user","content":[
                {"type":"input_text","text":USER_PROMPT+f"\nSoubor: {fname}"},
                {"type":"input_image","image_url":url,"detail":detail}
            ]}
        ],
        max_output_tokens=4000
    )
    return parse_json(response_text(resp))

def format_excel(writer):
    wb=writer.book; yellow=PatternFill('solid',fgColor='FFF2CC'); red=PatternFill('solid',fgColor='FFC7CE'); green=PatternFill('solid',fgColor='C6EFCE'); header=PatternFill('solid',fgColor='D9EAF7')
    for ws in wb.worksheets:
        ws.freeze_panes='A2'
        for c in ws[1]: c.fill=header; c.font=Font(bold=True); c.alignment=Alignment(horizontal='center')
        for col in ws.columns:
            ml=max(len(str(c.value)) if c.value is not None else 0 for c in col)
            ws.column_dimensions[col[0].column_letter].width=min(max(ml+2,10),60)
    if 'data' in wb.sheetnames:
        ws=wb['data']; heads=[c.value for c in ws[1]]; idx={h:i+1 for i,h in enumerate(heads)}
        for r in range(2,ws.max_row+1):
            status=ws.cell(r,idx.get('kontrola',1)).value
            if status=='ZKONTROLOVAT':
                for c in range(1,ws.max_column+1): ws.cell(r,c).fill=yellow
                ws.cell(r,idx['kontrola']).fill=red
            elif status=='OK': ws.cell(r,idx['kontrola']).fill=green

st.sidebar.header('Azure AI Foundry / OpenAI v1')
endpoint=st.sidebar.text_input('Endpoint / base_url', placeholder='https://...services.ai.azure.com/openai/v1')
api_key=st.sidebar.text_input('API key', type='password')
model=st.sidebar.text_input('Deployment / model name', value='gpt-5-mini')
st.sidebar.caption('U tohoto endpointu se API version ani temperature nezadává.')
st.sidebar.header('Zpracování')
detail=st.sidebar.selectbox('Detail obrázku', ['high','auto','low'], index=0)
max_side=st.sidebar.slider('Max. delší strana obrázku', 1200, 3000, 2200, 100)
limit=st.sidebar.number_input('Limit souborů pro test', min_value=0, value=1)

uploads=st.file_uploader('Nahraj ZIP nebo obrázky', type=['zip','jpg','jpeg','png','webp','bmp','tif','tiff'], accept_multiple_files=True)
if not uploads: st.stop()
files=iter_files(uploads)
if limit and limit>0: files=files[:int(limit)]
st.write(f'Nalezeno souborů: **{len(files)}**')

if st.button('Spustit extrakci', type='primary'):
    if not endpoint or not api_key or not model:
        st.error('Vyplň endpoint, API key a deployment/model name.'); st.stop()
    client=OpenAI(base_url=endpoint.rstrip('/'), api_key=api_key)
    rows=[]; errors=[]; prog=st.progress(0); status=st.empty()
    for i,(fname,b) in enumerate(files):
        status.write(f'Zpracovávám {i+1}/{len(files)}: {fname}')
        try:
            result=analyze(client,model,fname,b,detail,max_side)
            for row in result.get('rows',[]) or []:
                sap,start,konec,reasons=validate(row)
                rows.append({
                    'soubor':fname,'datum':str(result.get('datum','')).strip(),'smena':str(result.get('smena','')).strip().upper(),'zona':str(result.get('zona','')).strip().upper(),
                    'radek':row.get('radek',''),'zakazka_sap':sap,'zakaznik':str(row.get('zakaznik','')).strip().upper(),'balic':str(row.get('balic','')).strip().upper(),'start':start,'konec':konec,
                    'confidence':row.get('confidence',''),'document_confidence':result.get('document_confidence',''),
                    'kontrola':'ZKONTROLOVAT' if reasons or row.get('needs_review') else 'OK','duvod_kontroly':'; '.join(reasons),'model_reason':row.get('reason','')
                })
        except Exception as e:
            errors.append({'soubor':fname,'chyba':str(e)})
            rows.append({'soubor':fname,'kontrola':'ZKONTROLOVAT','duvod_kontroly':'API/JSON chyba: '+str(e)})
        prog.progress((i+1)/len(files)); time.sleep(0.2)
    df=pd.DataFrame(rows)
    preferred=['soubor','datum','smena','zona','radek','zakazka_sap','zakaznik','balic','start','konec','confidence','document_confidence','kontrola','duvod_kontroly','model_reason']
    if not df.empty: df=df[[c for c in preferred if c in df.columns]+[c for c in df.columns if c not in preferred]]
    st.dataframe(df,use_container_width=True,height=450)
    out=io.BytesIO()
    with pd.ExcelWriter(out,engine='openpyxl') as writer:
        df.to_excel(writer,sheet_name='data',index=False)
        if not df.empty and 'kontrola' in df: df[df['kontrola']=='ZKONTROLOVAT'].to_excel(writer,sheet_name='ke_kontrole',index=False)
        pd.DataFrame(errors).to_excel(writer,sheet_name='chyby_api',index=False)
        format_excel(writer)
    out.seek(0)
    st.download_button('Stáhnout XLSX',out,file_name='vykaz_baleni_foundry_v2.xlsx',mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
