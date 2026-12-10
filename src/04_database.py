"""Build data/clean/glp1.db (SQLite) from the cleaned CSVs. Safe to rerun: it rebuilds from scratch."""
import sqlite3
from pathlib import Path
import pandas as pd

CLEAN = Path("data/clean")
DB = CLEAN / "glp1.db"

STATES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon",
    "PA": "Pennsylvania", "PR": "Puerto Rico", "RI": "Rhode Island", "SC": "South Carolina",
    "SD": "South Dakota", "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}

# drug -> drug_group (active ingredient)
DRUGS = {
    "OZEMPIC": "semaglutide", "WEGOVY": "semaglutide", "RYBELSUS": "semaglutide",
    "SEMAGLUTIDE": "semaglutide",      # search term only, no Medicaid rows under this name
    "MOUNJARO": "tirzepatide", "ZEPBOUND": "tirzepatide",
    "TRULICITY": "dulaglutide",
    "VICTOZA": "liraglutide", "SAXENDA": "liraglutide", "LIRAGLUTIDE": "liraglutide",
    "BYETTA": "exenatide", "BYDUREON": "exenatide", "EXENATIDE": "exenatide",
    "FOUNDAYO": "orforglipron",
}

SCHEMA = """
CREATE TABLE states (
    code TEXT PRIMARY KEY,
    name TEXT NOT NULL
);
CREATE TABLE drugs (
    drug       TEXT PRIMARY KEY,
    drug_group TEXT NOT NULL            -- active ingredient
);
-- prescriptions / total_amount are NULL when every underlying row was suppressed (unknown, not zero)
CREATE TABLE medicaid_utilization (
    state         TEXT    NOT NULL REFERENCES states(code),
    year          INTEGER NOT NULL,
    quarter       INTEGER NOT NULL,
    drug          TEXT    NOT NULL REFERENCES drugs(drug),
    prescriptions INTEGER,
    total_amount  REAL,                 -- dollars reimbursed, before rebates
    n_rows        INTEGER NOT NULL,     -- source rows combined
    n_suppressed  INTEGER NOT NULL,     -- how many of those were suppressed
    PRIMARY KEY (state, year, quarter, drug)
);
-- Medicaid's own national totals (state "XX"); do not add to medicaid_utilization
CREATE TABLE medicaid_national (
    year          INTEGER NOT NULL,
    quarter       INTEGER NOT NULL,
    drug          TEXT    NOT NULL REFERENCES drugs(drug),
    prescriptions INTEGER,
    total_amount  REAL,
    n_rows        INTEGER NOT NULL,
    n_suppressed  INTEGER NOT NULL,
    PRIMARY KEY (year, quarter, drug)
);
-- US Google Trends, average of the quarter's months; 100 = peak month of any term
CREATE TABLE search_interest (
    year     INTEGER NOT NULL,
    quarter  INTEGER NOT NULL,
    drug     TEXT    NOT NULL REFERENCES drugs(drug),   -- the search term
    interest REAL    NOT NULL,
    PRIMARY KEY (year, quarter, drug)
);

-- Average monthly Medicaid enrollment per quarter, from src/06_enrollment.py (50 states + DC)
CREATE TABLE medicaid_enrollment (
    state                    TEXT    NOT NULL REFERENCES states(code),
    year                     INTEGER NOT NULL,
    quarter                  INTEGER NOT NULL,
    medicaid_enrollment      INTEGER NOT NULL,
    medicaid_chip_enrollment INTEGER NOT NULL,
    n_months                 INTEGER NOT NULL,   -- usable monthly counts behind the average
    footnotes                TEXT,               -- CMS notes on how the state counted
    PRIMARY KEY (state, year, quarter)
);

-- Hand-collected state coverage changes for GLP-1s used for obesity (data/clean/coverage_events.csv).
-- state is NULL for national changes that apply to every state.
CREATE TABLE coverage_events (
    state          TEXT REFERENCES states(code),
    effective_date TEXT NOT NULL,       -- YYYY-MM-DD
    date_precision TEXT NOT NULL CHECK (date_precision IN ('day', 'month')),
    change         TEXT NOT NULL CHECK (change IN ('added', 'dropped', 'restricted', 'reinstated', 'expanded', 'required')),
    drugs          TEXT NOT NULL,
    details        TEXT NOT NULL,
    source_type    TEXT NOT NULL CHECK (source_type IN ('state_official', 'news', 'research')),
    source_url     TEXT NOT NULL CHECK (source_url LIKE 'https://%')
);

-- All GLP-1 prescriptions per state and quarter, per 1,000 Medicaid enrollees.
-- Suppressed counts are missing from the sums, so small states are understated (see n_suppressed).
CREATE VIEW state_rates AS
SELECT u.state, u.year, u.quarter,
       SUM(u.prescriptions)  AS prescriptions,
       SUM(u.n_suppressed)   AS n_suppressed,
       SUM(u.n_rows)         AS n_rows,
       e.medicaid_enrollment,
       ROUND(1000.0 * SUM(u.prescriptions) / e.medicaid_enrollment, 2) AS rx_per_1000
FROM medicaid_utilization u
JOIN medicaid_enrollment e USING (state, year, quarter)
GROUP BY u.state, u.year, u.quarter;

-- Searches next to prescriptions, for the brands that have both
CREATE VIEW national_by_drug AS
SELECT s.year, s.quarter, s.drug, d.drug_group, s.interest, m.prescriptions, m.total_amount
FROM search_interest s
JOIN drugs d USING (drug)
LEFT JOIN medicaid_national m USING (year, quarter, drug)
WHERE s.drug <> 'SEMAGLUTIDE';

-- One row per quarter: all GLP-1 prescriptions and all five search terms added together
CREATE VIEW national_overall AS
SELECT m.year, m.quarter, m.prescriptions, m.total_amount, s.interest
FROM (SELECT year, quarter, SUM(prescriptions) AS prescriptions, SUM(total_amount) AS total_amount
      FROM medicaid_national GROUP BY year, quarter) m
JOIN (SELECT year, quarter, SUM(interest) AS interest
      FROM search_interest GROUP BY year, quarter) s USING (year, quarter);
"""


def summarize(df, keys):
    out = df.groupby(keys, as_index=False).agg(
        prescriptions=("number_of_prescriptions", lambda s: s.sum(min_count=1)),
        total_amount=("total_amount_reimbursed", lambda s: s.sum(min_count=1)),
        n_rows=("suppressed", "size"),
        n_suppressed=("suppressed", "sum"),
    )
    out["prescriptions"] = out["prescriptions"].astype("Int64")
    out["total_amount"] = out["total_amount"].round(2)
    return out


medicaid = summarize(pd.read_csv(CLEAN / "sdud_glp1.csv", dtype={"ndc": str}),
                     ["state", "year", "quarter", "drug"])
national = summarize(pd.read_csv(CLEAN / "sdud_glp1_national.csv", dtype={"ndc": str}),
                     ["year", "quarter", "drug"])

trends = pd.read_csv(CLEAN / "trends_us.csv", parse_dates=["date"])
trends = trends.melt(id_vars="date", var_name="drug", value_name="interest")
trends["drug"] = trends["drug"].str.upper()
trends["year"], trends["quarter"] = trends["date"].dt.year, trends["date"].dt.quarter
search = trends.groupby(["year", "quarter", "drug"], as_index=False)["interest"].mean().round(2)

tables = {
    "states": pd.DataFrame(STATES.items(), columns=["code", "name"]),
    "drugs": pd.DataFrame(DRUGS.items(), columns=["drug", "drug_group"]),
    "medicaid_utilization": medicaid,
    "medicaid_national": national,
    "search_interest": search,
    "medicaid_enrollment": pd.read_csv(CLEAN / "medicaid_enrollment.csv"),
    "coverage_events": pd.read_csv(CLEAN / "coverage_events.csv", dtype=str),
}
events = tables["coverage_events"]
pd.to_datetime(events["effective_date"], format="%Y-%m-%d")    # fails on a badly written date
assert not events.duplicated(["state", "effective_date", "change"]).any(), "duplicate coverage event"

DB.unlink(missing_ok=True)
con = sqlite3.connect(DB)
con.execute("PRAGMA foreign_keys = ON")     # reject any state or drug missing from the lookup tables
con.executescript(SCHEMA)
for name, df in tables.items():
    df.to_sql(name, con, if_exists="append", index=False)
    print(f"{name}: {len(df)} rows")
con.commit()
print(pd.read_sql("SELECT * FROM national_overall ORDER BY year, quarter", con).to_string(index=False))
con.close()
