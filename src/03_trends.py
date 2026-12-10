import time
from pathlib import Path
from pytrends.request import TrendReq

OUT = Path("data/clean"); OUT.mkdir(parents=True, exist_ok=True)

# All five terms go in one request (Google's limit), so they share one 0-100 scale:
# 100 = the single highest month for any of the terms.
TERMS = ["Ozempic", "Wegovy", "Mounjaro", "Zepbound", "semaglutide"]
TIMEFRAME = "2020-01-01 2026-11-30"   # through the last full month

pt = TrendReq(hl="en-US", tz=300)

for attempt in range(4):
    try:
        pt.build_payload(TERMS, timeframe=TIMEFRAME, geo="US")
        df = pt.interest_over_time()
        break
    except Exception as e:
        if attempt == 3:
            raise
        wait = 60 * (attempt + 1)
        print(f"retry ({e.__class__.__name__}: {e}), waiting {wait}s")
        time.sleep(wait)

if df.empty:
    raise SystemExit("Google returned no data; nothing saved. Try again later.")

df = df.drop(columns=["isPartial"], errors="ignore")
df.to_csv(OUT / "trends_us.csv")
print(df.shape)
print(df.groupby(df.index.year).mean().round(1))   # average interest per year
