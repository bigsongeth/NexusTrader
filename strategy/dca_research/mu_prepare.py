"""美光(MU)数据整备：MUUSDT perp(补 07-03) + 美股 42 年历史 -> parquet"""
import os, sys, glob, json, urllib.request
import pandas as pd
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from prepare_data import SCRATCH, OUT, KCOLS, resample, stats

def load_mu_klines():
    files = sorted(glob.glob(f"{SCRATCH}/data/binance/MUUSDT-1m-*.csv"))
    parts = []
    for f in files:
        df = pd.read_csv(f)
        if "open_time" not in df.columns:
            df = pd.read_csv(f, header=None, names=KCOLS)
        parts.append(df)
    df = pd.concat(parts)
    # 2026-07-03 日包缺失，用 fapi 补
    url = ("https://fapi.binance.com/fapi/v1/klines?symbol=MUUSDT&interval=1m"
           "&startTime=1783123200000&endTime=1783209599999&limit=1500")
    rows = json.load(urllib.request.urlopen(url, timeout=30))
    fill = pd.DataFrame(rows, columns=KCOLS)
    print(f"api fill 07-03: {len(fill)} bars")
    df = pd.concat([df, fill])
    df = df.drop_duplicates("open_time").sort_values("open_time")
    df["ts"] = pd.to_datetime(df["open_time"].astype("int64"), unit="ms", utc=True)
    return df.set_index("ts")[["open","high","low","close","volume"]].astype(float)

k = load_mu_klines()
k.to_parquet(f"{OUT}/perp_MUUSDT_1m.parquet")
stats("perp_MUUSDT_1m", k)
for rule, tag in [("5min","5m"), ("15min","15m"), ("1h","1h")]:
    resample(k, rule).to_parquet(f"{OUT}/perp_MUUSDT_{tag}.parquet")

fr = pd.read_csv(f"{SCRATCH}/data/binance/MUUSDT-funding-api.csv")
fr["ts"] = pd.to_datetime(fr["calc_time"], unit="ms", utc=True)
fr = fr.set_index("ts")[["last_funding_rate"]].rename(columns={"last_funding_rate": "rate"})
fr.to_parquet(f"{OUT}/funding_MUUSDT.parquet")
print(f"funding MUUSDT: n={len(fr)} mean={fr['rate'].mean()*100:.4f}%/8h "
      f"median={fr['rate'].median()*100:.4f}% min={fr['rate'].min()*100:.4f}% "
      f"max={fr['rate'].max()*100:.4f}% sum={fr['rate'].sum()*100:.2f}%")

for iv in ["1d","1h","5m","1m"]:
    df = pd.read_csv(f"{SCRATCH}/data/stocks/mu_{iv}.csv", index_col="ts")
    # 美股跨夏令时的 -04:00/-05:00 混合偏移会让 parse_dates 退化成 str，强制 UTC
    df.index = pd.to_datetime(df.index, utc=(iv != "1d"))
    df.columns = [c.lower() for c in df.columns]
    df = df[["open","high","low","close","volume"]].astype(float).dropna()
    assert (df[["open","high","low","close"]] > 0).all().all()
    df.to_parquet(f"{OUT}/stock_mu_{iv}.parquet")
    stats(f"stock_mu_{iv}", df)
print("MU_PREPARE_DONE")
