import re, requests, pandas as pd
from pathlib import Path

RAW = Path("data/raw"); RAW.mkdir(parents=True, exist_ok=True)
OUT = Path("data/clean"); OUT.mkdir(parents=True, exist_ok=True)

# year -> URL. Fill in the missing years from catalog.data.gov
URLS = {
    2020: "https://download.medicaid.gov/data/sdud2020_updatedJuly2026.csv",
    2021: "https://download.medicaid.gov/data/sdud-2021-updated.csv",
    2022: "https://download.medicaid.gov/data/sdud2022_updatedJuly2026.csv",
    2023: "https://download.medicaid.gov/data/sdud2023_updatedJuly2026.csv",
    2024: "https://download.medicaid.gov/data/sdud2024_updatedJuly2026.csv",
    2025: "https://download.medicaid.gov/data/sdud2025_updatedjuly2026.csv",
    2026: "https://download.medicaid.gov/data/sdud2026_updated11242026.csv",   # Q1-Q2 only so far
    # 2018: "...", 2019: "...",
}

GLP1 = ("OZEMPIC|WEGOVY|MOUNJARO|ZEPBOUND|TRULICITY|VICTOZA|RYBELSUS|"
        "SAXENDA|BYETTA|BYDUREON|FOUNDAYO|LIRAGLUT|SEMAGLUT|TIRZEPAT|DULAGLUT|"
        "EXENAT|EXANAT")   # EXANAT: a misspelling of generic exenatide in the 2026 file

def download(year, url):
    path = RAW / url.rsplit("/", 1)[-1]   # keep the original filename
    if path.exists():
        return path
    print(f"downloading {year} ...")
    with requests.get(url, stream=True, headers={"User-Agent": "Mozilla/5.0"}, timeout=120) as r:
        r.raise_for_status()
        with open(path, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
    return path

parts = []
for year, url in sorted(URLS.items()):
    try:
        path = download(year, url)
    except Exception as e:
        print(f"!! {year} failed: {e}")
        continue
    for chunk in pd.read_csv(path, chunksize=500_000, dtype=str):
        chunk.columns = [c.strip().lower().replace(" ", "_") for c in chunk.columns]
        hit = chunk[chunk["product_name"].str.contains(GLP1, case=False, na=False, regex=True)]
        if len(hit):
            parts.append(hit)
    print(f"{year} done")

df = pd.concat(parts, ignore_index=True)

# One name per drug: raw names are cut to 10 characters and vary in case ("OZEMPIC 0.", "Victoza 6M")
GENERICS = {"LIRAGLUT": "LIRAGLUTIDE", "SEMAGLUT": "SEMAGLUTIDE",
            "TIRZEPAT": "TIRZEPATIDE", "DULAGLUT": "DULAGLUTIDE",
            "EXENAT": "EXENATIDE", "EXANAT": "EXENATIDE"}
df["product_name"] = df["product_name"].str.strip()
df["drug"] = df["product_name"].str.upper().str.extract(f"({GLP1})", expand=False).replace(GENERICS)

# Text -> numbers. Suppressed rows stay blank (unknown), not zero.
NUMERIC = ["units_reimbursed", "number_of_prescriptions", "total_amount_reimbursed",
           "medicaid_amount_reimbursed", "non_medicaid_amount_reimbursed"]
df[NUMERIC] = df[NUMERIC].apply(pd.to_numeric)
df["suppressed"] = df.pop("suppression_used").str.strip().str.lower() == "true"

# State "XX" is the national total, so keep it apart from the states to avoid double counting
is_national = df["state"] == "XX"
states, national = df[~is_national], df[is_national]
states.to_csv(OUT / "sdud_glp1.csv", index=False)
national.to_csv(OUT / "sdud_glp1_national.csv", index=False)

print("state rows:", states.shape, " national rows:", national.shape)
print(states.groupby("drug")["suppressed"].agg(rows="size", share_suppressed="mean").round(2))
print(states.groupby(["year", "quarter"]).size())   # check every quarter is present
