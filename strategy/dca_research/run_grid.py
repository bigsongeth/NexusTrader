"""参数网格回测：6 数据集 × ~1620 配置，多进程并行

数据集与各自的 dev/tp 档位（按时间框架波动率缩放，tier 索引可跨数据集比较）：
  stock_*_1d  (23-26年)   dev {1.5,2.5,4}%   tp {2,3,5}%     cooldown 1 bar
  stock_*_1h  (2年)       dev {1,1.5,2.5}%   tp {1.5,2.5,4}% cooldown 12 bars
  perp_*_5m   (5周,真实资金费) dev {0.6,1,1.5}% tp {1,1.5,2.5}% cooldown 24 bars
"""
import os, sys, itertools, time
import numpy as np
import pandas as pd
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dca_backtest import DCAConfig, run_dca

DATA = os.path.join(HERE, "data")

DATASETS = {
    "hynix_1d":   dict(df="stock_skhynix_1d.parquet",  devs=[.015,.025,.04], tps=[.02,.03,.05], cooldown=1,  fund_drift=0.000542*3/1,   min_deals=30),
    "samsung_1d": dict(df="stock_samsung_1d.parquet",  devs=[.015,.025,.04], tps=[.02,.03,.05], cooldown=1,  fund_drift=0.000289*3/1,   min_deals=30),
    "hynix_1h":   dict(df="stock_skhynix_1h.parquet",  devs=[.01,.015,.025], tps=[.015,.025,.04], cooldown=12, fund_drift=0.000542/8,   min_deals=12),
    "samsung_1h": dict(df="stock_samsung_1h.parquet",  devs=[.01,.015,.025], tps=[.015,.025,.04], cooldown=12, fund_drift=0.000289/8,   min_deals=12),
    "hynix_5m":   dict(df="perp_SKHYNIXUSDT_5m.parquet", devs=[.006,.01,.015], tps=[.01,.015,.025], cooldown=24, funding="funding_SKHYNIXUSDT.parquet", min_deals=4),
    "samsung_5m": dict(df="perp_SAMSUNGUSDT_5m.parquet", devs=[.006,.01,.015], tps=[.01,.015,.025], cooldown=24, funding="funding_SAMSUNGUSDT.parquet", min_deals=4),
    # 美光：perp 3 个月 + 美股长历史（资金费均值 0.0245%/8h 折算漂移）
    "mu_1d":      dict(df="stock_mu_1d.parquet",  devs=[.015,.025,.04], tps=[.02,.03,.05], cooldown=1,  fund_drift=0.000245*3, min_deals=30),
    "mu_1h":      dict(df="stock_mu_1h.parquet",  devs=[.01,.015,.025], tps=[.015,.025,.04], cooldown=12, fund_drift=0.000245/8, min_deals=12),
    "mu_stock5m": dict(df="stock_mu_5m.parquet",  devs=[.006,.01,.015], tps=[.01,.015,.025], cooldown=24, fund_drift=0.000245/96, min_deals=4),
    "mu_5m":      dict(df="perp_MUUSDT_5m.parquet", devs=[.006,.01,.015], tps=[.01,.015,.025], cooldown=24, funding="funding_MUUSDT.parquet", min_deals=4),
}

STARTS = ["instant", "rsi_dip", "rsi_rec", "macd", "td9"]
STEP_SCALES = [1.0, 1.4]
VOL_SCALES = [1.0, 1.5, 2.0]
MAX_SOS = [4, 6, 8]
SLS = [None, 0.12]

_df = None
_funding = None
_spec = None
_sigs = None

def _init(ds_key):
    global _df, _funding, _spec, _sigs
    from dca_backtest import build_start_signal
    _spec = DATASETS[ds_key]
    _df = pd.read_parquet(os.path.join(DATA, _spec["df"]))
    _funding = None
    if _spec.get("funding"):
        _funding = pd.read_parquet(os.path.join(DATA, _spec["funding"]))["rate"]
    _sigs = {s: build_start_signal(_df, DCAConfig(start=s)) for s in STARTS}

def _run_one(args):
    ds_key, start, di, dev, step, vol, mso, ti, tp, sl = args
    cfg = DCAConfig(bo_usd=10, so_usd=10, max_so=mso, vol_scale=vol,
                    price_dev=dev, step_scale=step, tp_pct=tp, sl_pct=sl,
                    leverage=3.0, start=start, cooldown_bars=_spec["cooldown"],
                    label=f"{start}|d{di}|s{step}|v{vol}|n{mso}|t{ti}|sl{sl}")
    res = run_dca(_df, cfg,
                  funding_events=_funding,
                  funding_drift_per_bar=_spec.get("fund_drift", 0.0) if _funding is None else 0.0,
                  start_sig=_sigs[start])
    s = res.summary(_df.index)
    s.update(dataset=ds_key, start=start, dev_tier=di, dev=dev, step=step,
             vol=vol, max_so=mso, tp_tier=ti, tp=tp, sl=str(sl))
    return s

def grid_for(ds_key):
    spec = DATASETS[ds_key]
    combos = []
    for start, (di, dev), step, vol, mso, (ti, tp), sl in itertools.product(
            STARTS, enumerate(spec["devs"]), STEP_SCALES, VOL_SCALES,
            MAX_SOS, enumerate(spec["tps"]), SLS):
        combos.append((ds_key, start, di, dev, step, vol, mso, ti, tp, sl))
    return combos

def buy_hold(ds_key):
    df = pd.read_parquet(os.path.join(DATA, DATASETS[ds_key]["df"]))
    yrs = (df.index[-1] - df.index[0]).total_seconds() / (365.25*86400)
    roi = df["close"].iloc[-1] / df["close"].iloc[0] - 1
    ann = ((1+roi) ** (1/yrs) - 1) * 100
    return roi*100, ann, yrs

if __name__ == "__main__":
    t0 = time.time()
    all_rows = []
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None  # 可只跑部分数据集并与旧结果合并
    for ds in ([d for d in DATASETS if d in only] if only else DATASETS):
        combos = grid_for(ds)
        with ProcessPoolExecutor(max_workers=8, initializer=_init, initargs=(ds,)) as ex:
            rows = list(ex.map(_run_one, combos, chunksize=16))
        all_rows.extend(rows)
        bh_roi, bh_ann, yrs = buy_hold(ds)
        print(f"[{ds}] {len(rows)} configs done ({time.time()-t0:.0f}s)  "
              f"buy&hold: roi={bh_roi:.0f}% ann={bh_ann:.1f}%/y ({yrs:.1f}y)", flush=True)
    out = pd.DataFrame(all_rows)
    path = os.path.join(HERE, "grid_results.parquet")
    if only and os.path.exists(path):  # 合并：旧结果中同数据集的行被替换
        old = pd.read_parquet(path)
        out = pd.concat([old[~old.dataset.isin(only)], out], ignore_index=True)
    out.to_parquet(path)
    print(f"TOTAL {len(out)} runs in {time.time()-t0:.0f}s -> grid_results.parquet")
