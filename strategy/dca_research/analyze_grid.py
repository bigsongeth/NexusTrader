"""网格结果分析：硬过滤 -> 数据集内排名 -> 跨数据集家族稳健性排名"""
import os, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
df = pd.read_parquet(os.path.join(HERE, "grid_results.parquet"))
pd.set_option("display.width", 220, "display.max_columns", 40)

MIN_DEALS = {"hynix_1d": 25, "samsung_1d": 25, "hynix_1h": 10, "samsung_1h": 10,
             "hynix_5m": 3, "samsung_5m": 3,
             "mu_1d": 25, "mu_1h": 10, "mu_stock5m": 3, "mu_5m": 6}

df["min_deals"] = df["dataset"].map(MIN_DEALS)
df["family"] = (df.start + "|d" + df.dev_tier.astype(str) + "|s" + df.step.astype(str)
                + "|v" + df.vol.astype(str) + "|n" + df.max_so.astype(str)
                + "|t" + df.tp_tier.astype(str) + "|sl" + df.sl)

ok = df[(~df.liq) & (df.deals >= df.min_deals) & (df.win_rate >= 0.55)
        & (df.mfd_pct >= -45) & (df.roi_pct > 0)].copy()

# 风险调整分：年化收益 × MFD 折扣（MFD 为负）
ok["score"] = ok.annual_pct * (1 + ok.mfd_pct / 100)

print("=== 过滤存活率 ===")
print(df.groupby("dataset").size().rename("total").to_frame()
      .join(ok.groupby("dataset").size().rename("passed")).fillna(0).astype(int))

print("\n=== 各数据集 Top 8 (risk-adjusted) ===")
cols = ["label", "deals", "win_rate", "roi_pct", "annual_pct", "mfd_pct", "mdd_pct",
        "avg_days", "max_so_used", "exposure_pct", "funding", "fees", "score"]
for ds, g in ok.groupby("dataset"):
    top = g.nlargest(8, "score")[cols].round(2)
    print(f"\n--- {ds} ---")
    print(top.to_string(index=False))

# ---- 跨数据集稳健性：家族在每个数据集内的百分位排名的平均 ----
ok["pct_rank"] = ok.groupby("dataset")["score"].rank(pct=True)
fam = (ok.groupby("family")
       .agg(n_ds=("dataset", "nunique"), mean_rank=("pct_rank", "mean"),
            mean_annual=("annual_pct", "mean"), worst_mfd=("mfd_pct", "min"),
            mean_win=("win_rate", "mean"), mean_days=("avg_days", "mean"))
       .query("n_ds >= 8")           # 至少在 8/10 个数据集上通过过滤
       .sort_values("mean_rank", ascending=False))

print("\n=== 跨数据集稳健家族 Top 15 (至少通过 8/10 个数据集过滤) ===")
print(fam.head(15).round(3).to_string())

champ = "rsi_dip|d1|s1.4|v1.5|n8|t2|slNone"
print("\n=== 冠军 A 家族在各数据集的表现 ===")
acols = ["dataset","deals","win_rate","roi_pct","annual_pct","mfd_pct","avg_days","exposure_pct"]
print(ok[ok.family == champ][acols].round(2).to_string(index=False))
if champ in fam.index:
    r = fam.index.get_loc(champ)
    print(f"\n冠军 A 总排名: #{r+1}/{len(fam)}  n_ds={fam.loc[champ,'n_ds']}  mean_rank={fam.loc[champ,'mean_rank']:.3f}")
else:
    print("\n⚠️ 冠军 A 未达到 8/10 过滤线，需检查在哪些数据集失守")
    sub = df[df.family == champ][acols + ["liq"]]
    print(sub.round(2).to_string(index=False))

fam.to_csv(os.path.join(HERE, "family_ranks.csv"))
ok.to_parquet(os.path.join(HERE, "grid_passed.parquet"))
print("\nsaved family_ranks.csv / grid_passed.parquet")
