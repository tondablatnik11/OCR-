# Výkaz balení → Excel přes Azure OpenAI Vision

Tato Streamlit aplikace zpracuje ZIP nebo jednotlivé fotografie formuláře „VÝKAZ BALENÍ“ pomocí Azure OpenAI vision modelu a vytvoří jeden XLSX.

## Co potřebuješ v Azure

1. Azure OpenAI resource.
2. Nasazený vision-capable model, například GPT-4o / GPT-4o mini / GPT-4.1 mini podle dostupnosti ve tvém regionu.
3. Endpoint, API key a název deploymentu.

## Streamlit Cloud / lokálně

Použij soubory:

- `app.py`
- `requirements.txt`
- `runtime.txt`

Spuštění lokálně:

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Doporučený postup

1. Nejdřív nahraj 1 až 3 fotky.
2. Zadej Azure OpenAI endpoint, API key, deployment name.
3. Spusť extrakci.
4. Zkontroluj Excel.
5. Teprve potom nahraj ZIP se všemi 180 fotografiemi.

## Validace

Aplikace automaticky označí řádky jako `ZKONTROLOVAT`, pokud:

- SAP zakázka nemá přesně 10 číslic,
- chybí zákazník,
- START/KONEC není ve formátu HH:MM,
- KONEC je dříve než START,
- model sám označí řádek jako nejistý.

## Bezpečnost

API klíč se zadává do UI jako password pole a neukládá se do souboru. Pokud aplikaci nasadíš veřejně, nastav přístup jen pro oprávněné uživatele.
