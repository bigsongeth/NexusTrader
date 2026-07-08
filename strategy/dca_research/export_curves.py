"""导出 dashboard 用的降采样权益曲线 JSON"""
import os, sys, json
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from deep_dive import FINALISTS, ALL, run_on

def downsample(idx, eq, cap, n=360):
    pct = (eq / cap - 1) * 100
    if len(pct) > n:
        pos = np.linspace(0, len(pct) - 1, n).astype(int)
    else:
        pos = np.arange(len(pct))
    return [[idx[i].strftime("%Y-%m-%d %H:%M"), round(float(pct[i]), 3)] for i in pos]

out = {}
targets = [("A-RSI稳健型", k) for k in ALL] + \
          [(nm, k) for nm in ("B-TD9进攻型", "C-RSI保守型") for k in ("hynix_1m", "samsung_1m")]
for name, ds in targets:
    s, res, df = run_on(ds, ALL[ds], name)
    out[f"{name.split('-')[0]}|{ds}"] = dict(
        curve=downsample(df.index, res.equity, res.capital),
        roi=round(s["roi_pct"], 2), mfd=round(s["mfd_pct"], 1), deals=int(s["deals"]),
        win=round((s["win_rate"] or 0) * 100, 1), avg_days=round(s["avg_days"], 2) if s["avg_days"] == s["avg_days"] else None,
    )

with open(os.path.join(HERE, "curves.json"), "w") as f:
    json.dump(out, f, ensure_ascii=False)
print("exported", len(out), "curves ->", os.path.join(HERE, "curves.json"))

# 组装 dashboard：模板 + 曲线数据 -> dca_dashboard.html
tpl = open(os.path.join(HERE, "dashboard_template.html")).read()
html = tpl.replace("__CURVES__", json.dumps(out, ensure_ascii=False))
with open(os.path.join(HERE, "dca_dashboard.html"), "w") as f:
    f.write(html)
print("built dca_dashboard.html")
