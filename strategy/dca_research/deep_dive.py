"""决赛圈：Top3 候选 × 全数据集深度验证 + 资金费敏感性 + 1m 精细复核 + 图表输出"""
import os, sys, json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from dca_backtest import DCAConfig, run_dca
from run_grid import DATASETS, DATA

# tier -> 各时间框架实参
DEV = {"1d": [.015,.025,.04], "1h": [.01,.015,.025], "5m": [.006,.01,.015], "1m": [.006,.01,.015]}
TP  = {"1d": [.02,.03,.05],  "1h": [.015,.025,.04], "5m": [.01,.015,.025], "1m": [.01,.015,.025]}

FINALISTS = {
    # name: (start, dev_tier, step, vol, max_so, tp_tier, sl)
    "A-RSI稳健型":  ("rsi_dip", 1, 1.4, 1.5, 8, 2, None),   # 6/6 数据集通过, worst MFD -27.9%
    "B-TD9进攻型":  ("td9",     2, 1.0, 1.5, 8, 2, None),   # mean_rank 最高 0.825
    "C-RSI保守型":  ("rsi_dip", 2, 1.0, 1.5, 8, 1, None),   # worst MFD 最低 -19.8%
}

EXTRA = {  # perp 1m 精细复核
    "hynix_1m":   dict(df="perp_SKHYNIXUSDT_1m.parquet", tf="1m", cooldown=120, funding="funding_SKHYNIXUSDT.parquet", min_deals=0),
    "samsung_1m": dict(df="perp_SAMSUNGUSDT_1m.parquet", tf="1m", cooldown=120, funding="funding_SAMSUNGUSDT.parquet", min_deals=0),
    "mu_1m":      dict(df="perp_MUUSDT_1m.parquet", tf="1m", cooldown=120, funding="funding_MUUSDT.parquet", min_deals=0),
}

def tf_of(ds):
    tf = ds.rsplit("_", 1)[1]
    return "5m" if tf == "stock5m" else tf

def make_cfg(name, spec_tf, cooldown):
    start, di, step, vol, mso, ti, sl = FINALISTS[name]
    return DCAConfig(bo_usd=10, so_usd=10, max_so=mso, vol_scale=vol,
                     price_dev=DEV[spec_tf][di], step_scale=step,
                     tp_pct=TP[spec_tf][ti], sl_pct=sl, leverage=3.0,
                     start=start, cooldown_bars=cooldown, label=name)

def run_on(ds_key, spec, name, fund_mult=1.0):
    df = pd.read_parquet(os.path.join(DATA, spec["df"]))
    tf = tf_of(ds_key)
    cfg = make_cfg(name, tf, spec["cooldown"])
    funding = None
    drift = 0.0
    if spec.get("funding"):
        funding = pd.read_parquet(os.path.join(DATA, spec["funding"]))["rate"] * fund_mult
    else:
        drift = spec.get("fund_drift", 0.0) * fund_mult
    res = run_dca(df, cfg, funding_events=funding, funding_drift_per_bar=drift)
    s = res.summary(df.index)
    s.update(dataset=ds_key, name=name, fund_mult=fund_mult)
    return s, res, df

ALL = {}
ALL.update({k: dict(v, tf=tf_of(k)) for k, v in DATASETS.items()})
ALL.update(EXTRA)

rows = []
curves = {}
for name in FINALISTS:
    for ds_key, spec in ALL.items():
        s, res, df = run_on(ds_key, spec, name)
        rows.append(s)
        if name == "A-RSI稳健型" or ds_key in ("hynix_1m", "samsung_1m"):
            curves[(name, ds_key)] = (df.index, res.equity, res.capital)
    # 资金费敏感性：股票数据集 ×2 资金费
    for ds_key in ["hynix_1d", "samsung_1d", "hynix_1h", "samsung_1h", "mu_1d", "mu_1h"]:
        s, _, _ = run_on(ds_key, ALL[ds_key], name, fund_mult=2.0)
        s["dataset"] = ds_key + "_fund2x"
        rows.append(s)

out = pd.DataFrame(rows)
cols = ["name","dataset","deals","win_rate","roi_pct","annual_pct","mfd_pct","mdd_pct",
        "avg_days","max_days","max_so_used","exposure_pct","funding","fees","liq","sl_hits"]
out = out[cols + ["fund_mult"]]
out.to_csv(os.path.join(HERE, "finalists.csv"), index=False)
pd.set_option("display.width", 240)
print(out.round(2).to_string(index=False))

# ---- 图：冠军权益曲线 ----
os.makedirs(os.path.join(HERE, "charts"), exist_ok=True)
plt.rcParams.update({"figure.facecolor": "white", "axes.grid": True, "grid.alpha": .3})
for (name, ds_key), (idx, eq, cap) in curves.items():
    fig, ax = plt.subplots(figsize=(10, 3.2), dpi=110)
    ax.plot(idx, eq / cap * 100 - 100, lw=1.0, color="#0a7f5f")
    ax.set_title(f"[{name.split('-')[0]}] {ds_key}  equity % (capital={cap:.0f}U)")
    ax.set_ylabel("PnL % of capital")
    fig.tight_layout()
    p = os.path.join(HERE, "charts", f"eq_{name.split('-')[0]}_{ds_key}.png")
    fig.savefig(p); plt.close(fig)
    print("chart:", p)
print("DEEP_DIVE_DONE")
