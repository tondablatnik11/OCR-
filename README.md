# Streamlit aplikace: Výkaz balení → Excel

Aplikace vezme ZIP nebo více fotografií formuláře „VÝKAZ BALENÍ“, vyřízne buňky podle stejné šablony a vytvoří jeden Excel.

## Nově: označení nejistých řádků

Aplikace označí řádky, kde OCR není jisté nebo kde hodnota nesedí pravidlům:

- nízká jistota celé řádky,
- nízká jistota konkrétní buňky,
- chybějící SAP, zákazník, START nebo KONEC,
- SAP nemá délku 9 až 12 číslic,
- START/KONEC nemá formát `HH:MM`,
- KONEC je dříve než START.

Ve výsledném Excelu:

- žlutý řádek = řádek ke kontrole,
- červená buňka = konkrétní podezřelá hodnota,
- list `ke_kontrole` obsahuje pouze problematické řádky,
- sloupec `duvod_kontroly` vysvětluje proč byl řádek označen.

## Instalace

Doporučeno Python 3.10 nebo 3.11.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/Mac:
source .venv/bin/activate

pip install -r requirements.txt
```

## Spuštění

```bash
streamlit run app.py
```

## Doporučený postup

1. Nahraj nejdřív 3 až 5 fotek.
2. Klikni na „Spustit zpracování“.
3. Zkontroluj náhled narovnání a Excel.
4. Pokud buňky nesedí, uprav v levém panelu souřadnice tabulky.
5. Nastav toleranci:
   - `Minimální jistota celého řádku`,
   - `Minimální jistota jednotlivé buňky`.
6. Až bude výsledek sedět, nahraj ZIP se všemi fotografiemi.

## Poznámky

- OCR rukopisu nebude 100%.
- Označení je záměrně spíše opatrné, aby se podezřelé řádky neztratily.
- Podpis je standardně ignorovaný.
