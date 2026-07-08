"""数据整备：币安 1m K线 + 资金费率 + 韩股复权历史 -> 统一 parquet

输出到 strategy/dca_research/data/：
  perp_{sym}_1m.parquet / _5m / _15m / _1h   (UTC)
  stock_{name}_1d.parquet (2000-, 乘法复权)  stock_{name}_1h.parquet (2年, KST)
  funding_{sym}.parquet
"""
import os, glob, sys
import pandas as pd
import numpy as np

SCRATCH = "/private/tmp/claude-501/-Users-bigsong-project-QuanterSong-NexusTrader/2ab8a27a-569a-4e05-926d-f8fde233d381/scratchpad"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data")
os.makedirs(OUT, exist_ok=True)
PROXY = {"https": "http://127.0.0.1:7897", "http": "http://127.0.0.1:7897"}

KCOLS = ["open_time","open","high","low","close","volume","close_time",
         "quote_volume","count","taker_buy_volume","taker_buy_quote_volume","ignore"]

def load_klines(sym):
    files = sorted(glob.glob(f"{SCRATCH}/data/binance/{sym}-1m-*.csv"))
    parts = []
    for f in files:
        df = pd.read_csv(f)
        if "open_time" not in df.columns:          # 无表头的旧格式
            df = pd.read_csv(f, header=None, names=KCOLS)
        parts.append(df)
    df = pd.concat(parts).drop_duplicates("open_time").sort_values("open_time")
    df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    df = df.set_index("ts")[["open","high","low","close","volume"]].astype(float)
    return df

def resample(df, rule):
    o = df["open"].resample(rule).first()
    h = df["high"].resample(rule).max()
    l = df["low"].resample(rule).min()
    c = df["close"].resample(rule).last()
    v = df["volume"].resample(rule).sum()
    out = pd.DataFrame({"open":o,"high":h,"low":l,"close":c,"volume":v}).dropna()
    return out

def load_funding(sym):
    f = f"{SCRATCH}/data/binance/{sym}-fundingRate-2026-06.csv"
    df = pd.read_csv(f)
    df["ts"] = pd.to_datetime(df["calc_time"], unit="ms", utc=True)
    df = df.set_index("ts")[["last_funding_rate"]].rename(columns={"last_funding_rate":"rate"})
    # 补 7 月资金费（fapi 现已可访问）
    try:
        import requests
        r = requests.get("https://fapi.binance.com/fapi/v1/fundingRate",
                         params={"symbol": sym, "startTime": 1782864000000, "limit": 1000},
                         proxies=PROXY, timeout=20)
        jr = pd.DataFrame(r.json())
        if len(jr):
            jr["ts"] = pd.to_datetime(jr["fundingTime"].astype(int), unit="ms", utc=True)
            jr["rate"] = jr["fundingRate"].astype(float)
            df = pd.concat([df, jr.set_index("ts")[["rate"]]])
            df = df[~df.index.duplicated()].sort_index()
    except Exception as e:
        print(f"  july funding fetch failed: {e}")
    return df

def fix_stock_daily(ticker, name):
    """auto_adjust 长历史会出负价：改用 raw + Adj Close 乘法复权"""
    os.environ.setdefault("HTTPS_PROXY", "http://127.0.0.1:7897")
    import yfinance as yf
    df = yf.download(ticker, period="max", interval="1d", auto_adjust=False, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    factor = df["Adj Close"] / df["Close"]
    out = pd.DataFrame({
        "open": df["Open"] * factor, "high": df["High"] * factor,
        "low": df["Low"] * factor,  "close": df["Adj Close"],
        "volume": df["Volume"],
    })
    out.index.name = "ts"
    bad = (out[["open","high","low","close"]] <= 0).any(axis=1)
    if bad.any():  # 早年重组/缩股导致雅虎复权价为负（如海力士 2003 年 21:1），截取其后
        last_bad = out.index[bad][-1]
        out = out.loc[out.index > last_bad]
        print(f"  {name}: dropped corrupted rows before {last_bad.date()}")
    assert (out[["open","high","low","close"]] > 0).all().all(), f"{name}: negative prices remain!"
    assert len(out) > 1000, f"{name}: too little clean history"
    return out

def load_stock_intraday(name, interval):
    f = f"{SCRATCH}/data/stocks/{name}_{interval}.csv"
    df = pd.read_csv(f, parse_dates=["ts"], index_col="ts")
    df.columns = [c.lower() for c in df.columns]
    df = df[["open","high","low","close","volume"]].astype(float).dropna()
    assert (df[["open","high","low","close"]] > 0).all().all()
    return df

def stats(tag, df):
    ret = df["close"].pct_change().dropna()
    bar_per_day = {"1m":1440,"5m":288,"1h":24}.get(tag.split("_")[-1], 1)
    dvol = ret.std() * np.sqrt(bar_per_day)
    wk = df.index.dayofweek.isin([5,6]).sum() if hasattr(df.index, "dayofweek") else 0
    print(f"{tag:22s} rows={len(df):7d}  {df.index[0]} -> {df.index[-1]}  "
          f"px[{df['close'].min():.2f},{df['close'].max():.2f}] dailyVol≈{dvol*100:.2f}% weekendBars={wk}")

if __name__ == "__main__":
    for sym in ["SKHYNIXUSDT", "SAMSUNGUSDT"]:
        k = load_klines(sym)
        k.to_parquet(f"{OUT}/perp_{sym}_1m.parquet")
        stats(f"perp_{sym}_1m", k)
        for rule, tag in [("5min","5m"), ("15min","15m"), ("1h","1h")]:
            r = resample(k, rule)
            r.to_parquet(f"{OUT}/perp_{sym}_{tag}.parquet")
        fr = load_funding(sym)
        fr.to_parquet(f"{OUT}/funding_{sym}.parquet")
        print(f"  funding {sym}: n={len(fr)} mean={fr['rate'].mean()*100:.4f}%/8h "
              f"median={fr['rate'].median()*100:.4f}% min={fr['rate'].min()*100:.4f}% max={fr['rate'].max()*100:.4f}% "
              f"sum={fr['rate'].sum()*100:.2f}%  (+=多头付费)")
    for tk, name in [("005930.KS","samsung"), ("000660.KS","skhynix")]:
        d = fix_stock_daily(tk, name)
        d.to_parquet(f"{OUT}/stock_{name}_1d.parquet")
        stats(f"stock_{name}_1d", d)
        for iv in ["1h","5m"]:
            s = load_stock_intraday(name, iv)
            s.to_parquet(f"{OUT}/stock_{name}_{iv}.parquet")
            stats(f"stock_{name}_{iv}", s)
    print("PREPARE_DONE")
