# GLP-1 Medicaid Tracker

Medicaid publishes each state's prescription data months after a quarter ends. This project estimates GLP-1
prescriptions (Ozempic, Wegovy, Mounjaro, Zepbound and others) for the quarters not yet published, in all 50
states and DC, and flags unusual changes such as the drops that follow a state ending coverage for weight loss.

**Live app:** https://glp-1-drug-versus-trends-jzd2qeytx2gjqnrinqvwyi.streamlit.app

## What's in the app
- **State:** prescriptions by quarter with the forecast and its range, coverage changes, unusual-change flags with
  likely reasons, and the drug mix.
- **All states:** early warnings and a table of every state.
- **Accuracy:** the model compared with simple baselines.
- **National trends:** the report's three national charts (prescriptions vs. searches, drug mix, searches by
  drug), each with a short description. The same images are in `figures/`.
- **Methods & limits:** data sources and what the tool can't tell you.

## Data
| Source | Used for |
|---|---|
| [Medicaid State Drug Utilization Data](https://data.medicaid.gov) (CMS) | Prescriptions and spending by state, drug and quarter, 2020 to 2026 Q2 |
| [Medicaid enrollment](https://data.medicaid.gov) (CMS) | Prescriptions per 1,000 enrollees |
| Google Trends | US search interest in five GLP-1 terms |
| `data/clean/coverage_events.csv` | Hand-collected state coverage changes, each with a source |

Raw downloads (about 3 GB) are not in the repository; `data/clean/` holds everything the app and model need.

## How the forecast works
A coverage rule (when a state ends weight-loss coverage, the weight-loss brands' share disappears) plus a
gradient boosting model that learns what the rule misses. Tested on every quarter from 2024 Q1 to 2026 Q2 using
only data published at the time: 13.1% error, against 17.3% for repeating the last published value. These scores
are somewhat optimistic because the coverage rules were designed after seeing the 2026 cuts; see the app's
Accuracy page.

## Run it on your computer
Needs Python 3.9 to 3.12 and git. The cleaned data and database are included, so nothing needs downloading.
```
git clone https://github.com/sobianav/GLP-1-drug-versus-trends.git
cd GLP-1-drug-versus-trends
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
streamlit run app/app.py
```
The app opens in your browser at http://localhost:8501. Press Ctrl+C in the terminal to stop it.

## Rebuild from scratch
Optional: only needed to refresh the data. The first script downloads about 3 GB. Run from the project folder,
in order, for example `python src/01_medicaid.py`:

| Script | What it does |
|---|---|
| `src/01_medicaid.py` | Downloads Medicaid prescription files and keeps GLP-1 rows |
| `src/03_trends.py` | Downloads Google Trends data (values shift slightly with each download) |
| `src/06_enrollment.py` | Downloads Medicaid enrollment and averages it by quarter |
| `src/04_database.py` | Builds `data/clean/glp1.db` |
| `src/05_analysis.py` | Charts and statistics for the 2020-2025 report |
| `src/07_features.py` | Builds the model's training table, with a check that no input uses future data |
| `src/08_model.py` | Tests the models and makes the live forecasts |
| `src/09_flags.py` | Flags unusual changes |

## Limits
Medicaid only; prescriptions, not patients or outcomes; spending is before manufacturer rebates; counts under 11
are hidden for privacy, so small states are undercounted; diabetes and weight-loss use can't be separated.
