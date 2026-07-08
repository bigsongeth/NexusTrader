"""生成回测明细查看器：逐笔交易 + K线买卖点标记 + 权益曲线（自包含 HTML）"""
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from deep_dive import FINALISTS, ALL, run_on, make_cfg, tf_of
from dca_backtest import deal_margin_used

CAND = "A-RSI稳健型"
DATASETS_TO_SHOW = {
    "mu_1m":    "美光 MUUSDT perp · 1分钟 · 3个月 · 真实资金费",
    "hynix_1m": "海力士 SKHYNIXUSDT perp · 1分钟 · 5周 · 真实资金费",
    "mu_1d":    "美光 MU 美股 · 日线 · 1984→2026 (42年)",
    "hynix_1d": "海力士 000660.KS · 日线 · 2002→2026 (23.5年)",
}

def ds_line(idx, vals, n):
    """降采样为 [epoch_sec, value]"""
    pos = np.linspace(0, len(vals) - 1, min(n, len(vals))).astype(int)
    return [[int(idx[i].timestamp()), round(float(vals[i]), 2)] for i in pos]

def candles(df, i0, i1, max_n=360):
    seg = df.iloc[i0:i1 + 1]
    stride = max(1, len(seg) // max_n)
    out = []
    for j in range(0, len(seg), stride):
        w = seg.iloc[j:j + stride]
        out.append([int(w.index[0].timestamp()), round(float(w["open"].iloc[0]), 2),
                    round(float(w["high"].max()), 2), round(float(w["low"].min()), 2),
                    round(float(w["close"].iloc[-1]), 2)])
    return out, stride

DATA = {}
for ds_key, label in DATASETS_TO_SHOW.items():
    s, res, df = run_on(ds_key, ALL[ds_key], CAND)
    cfg = make_cfg(CAND, tf_of(ds_key), ALL[ds_key]["cooldown"])
    deals_js = []
    for n, d in enumerate(res.deals, 1):
        dur_h = (df.index[d.close_i] - df.index[d.open_i]).total_seconds() / 3600
        pad = max(10, (d.close_i - d.open_i) // 4)
        i0, i1 = max(0, d.open_i - pad), min(len(df) - 1, d.close_i + pad)
        win, stride = candles(df, i0, i1)
        margin = deal_margin_used(cfg, d.so_used)
        exit_px = d.fills[-1][1] if d.fills and d.fills[-1][3] in ("TP", "SL", "LIQ") else None
        deals_js.append(dict(
            id=n, openT=int(df.index[d.open_i].timestamp()), closeT=int(df.index[d.close_i].timestamp()),
            entry=round(d.entry, 2), avg=round(d.avg, 2),
            exitPx=round(exit_px, 2) if exit_px else None,
            pnl=round(d.pnl, 2), pnlPct=round(d.pnl / margin * 100, 2), margin=round(margin, 1),
            so=d.so_used, durH=round(dur_h, 1), reason=d.reason,
            mfd=round(d.mfd * 100, 1), cost=round(d.fees + d.funding, 2),
            tpPx=round(d.avg * (1 + cfg.tp_pct), 2),
            fills=[[int(df.index[i].timestamp()), round(px, 2), round(q, 4), k] for i, px, q, k, _ in d.fills],
            win=win, stride=stride,
        ))
    summ = s
    DATA[ds_key] = dict(
        label=label,
        tf=tf_of(ds_key),
        summary=dict(deals=int(summ["deals"]), win=round((summ["win_rate"] or 0) * 100, 1),
                     roi=round(summ["roi_pct"], 2), pnl=round(summ["pnl"], 2),
                     capital=round(summ["capital"], 1), mfd=round(summ["mfd_pct"], 1),
                     mdd=round(summ["mdd_pct"], 1),
                     avg_days=round(summ["avg_days"], 2), max_days=round(summ["max_days"], 1),
                     fees=round(summ["fees"], 2), funding=round(summ["funding"], 2),
                     max_so=int(summ["max_so_used"]), exposure=round(summ["exposure_pct"], 1)),
        overview=ds_line(df.index, df["close"].to_numpy(), 2200),
        equity=ds_line(df.index, (res.equity / res.capital - 1) * 100, 1200),
        deals=deals_js,
    )
    print(ds_key, "deals:", len(deals_js))

tpl = open(os.path.join(HERE, "viewer_template.html")).read()
html = tpl.replace("__DATA__", json.dumps(DATA, ensure_ascii=False, separators=(",", ":")))
out = os.path.join(HERE, "dca_viewer.html")
open(out, "w").write(html)
print("built", out, f"{os.path.getsize(out)/1e6:.1f} MB")
