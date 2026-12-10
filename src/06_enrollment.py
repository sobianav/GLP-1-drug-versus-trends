"""Medicaid enrollment by state and quarter, so prescriptions can be compared per enrollee.

Source: CMS "State Medicaid and CHIP Applications, Eligibility Determinations, and
Enrollment Data" (monthly, one row per state). Writes data/clean/medicaid_enrollment.csv.
"""
from pathlib import Path
import pandas as pd
import requests

RAW = Path("data/raw/enrollment"); RAW.mkdir(parents=True, exist_ok=True)
OUT = Path("data/clean")

# CMS replaces this file every month with a new name. To update, find the current link at
# https://data.medicaid.gov (search "Applications, Eligibility Determinations, and Enrollment").
URL = "https://download.medicaid.gov/data/pi-dataset-november-2026-release.csv"
FIRST, LAST = "202001", "202606"          # same quarters as the prescription data

path = RAW / URL.rsplit("/", 1)[-1]
if not path.exists():
    print("downloading enrollment data ...")
    r = requests.get(URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=300)
    r.raise_for_status()
    tmp = path.with_suffix(".part")      # write to a temp name so a failed download isn't reused
    tmp.write_bytes(r.content)
    tmp.rename(path)

df = pd.read_csv(path, dtype=str)
# Each month appears twice: "P" (preliminary) and "U" (updated). Keep the updated count.
df = df[(df["Preliminary or Updated"] == "U") & df["Reporting Period"].between(FIRST, LAST)]

monthly = pd.DataFrame({
    "state": df["State Abbreviation"],
    "year": df["Reporting Period"].str[:4].astype(int),
    "quarter": (df["Reporting Period"].str[4:].astype(int) - 1) // 3 + 1,
    "medicaid_enrollment": pd.to_numeric(df["Total Medicaid Enrollment"].str.replace(",", "")),
    "medicaid_chip_enrollment": pd.to_numeric(df["Total Medicaid and CHIP Enrollment"].str.replace(",", "")),
    "footnotes": df["Total Medicaid Enrollment - footnotes"].fillna(""),
})
# A state that couldn't report a month shows 0 (e.g. Rhode Island, Dec 2024). Treat it as missing.
cols = ["medicaid_enrollment", "medicaid_chip_enrollment"]
monthly[cols] = monthly[cols].mask(monthly[cols] == 0)
print("months treated as missing:", monthly.loc[monthly["medicaid_enrollment"].isna(), ["state", "year", "quarter"]]
      .to_dict("records"))

# Quarterly value = average of the quarter's monthly counts (n_months says how many were usable)
quarterly = monthly.groupby(["state", "year", "quarter"], as_index=False).agg(
    medicaid_enrollment=("medicaid_enrollment", "mean"),
    medicaid_chip_enrollment=("medicaid_chip_enrollment", "mean"),
    n_months=("medicaid_enrollment", "count"),
    # CMS notes on how a state counted (e.g. "Includes Retroactive Enrollments"), kept for reference
    footnotes=("footnotes", lambda s: "; ".join(sorted({p.strip() for x in s for p in x.split(";") if p.strip()}))),
)
for col in ["medicaid_enrollment", "medicaid_chip_enrollment"]:
    quarterly[col] = quarterly[col].round().astype(int)

# Checks: 51 places (50 states + DC), 24 quarters each, 3 months per quarter, no gaps
n_quarters = (int(LAST[:4]) - int(FIRST[:4])) * 4 + (int(LAST[4:]) - 1) // 3 + 1
assert quarterly["state"].nunique() == 51, quarterly["state"].nunique()
assert (quarterly.groupby("state").size() == n_quarters).all(), "a state is missing quarters"
assert (quarterly["n_months"] >= 2).all(), "a quarter has fewer than 2 usable months"
assert quarterly["medicaid_enrollment"].gt(0).all()

quarterly.to_csv(OUT / "medicaid_enrollment.csv", index=False)
print(quarterly.shape)
us = quarterly.groupby(["year", "quarter"])["medicaid_enrollment"].sum() / 1e6
print("US Medicaid enrollment (millions), first quarter of each year:")
print(us.xs(1, level="quarter").round(1).to_string())
