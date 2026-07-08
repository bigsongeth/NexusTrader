"""DCA（马丁格尔式加仓）回测引擎

模型与 3Commas / 用户截图机器人对齐：
  首单(BO) -> 按价差梯度挂加仓限价单(SO, 金额×vol_scale, 价差×step_scale)
  -> 整体均价止盈(TP) / 均价止损(SL) -> 冷却 -> 等待下一次开仓信号

执行模型（对齐 3Commas 官方回测语义、并取保守侧）：
  - 信号在 K 线收盘确认，首单在下一根 K 线开盘价成交（taker）
  - SO 为挂单：bar.low <= 档位价 即按档位价成交（maker）
  - 同一根 K 线内先处理 SO、再查 SL；当根有 SO 成交时禁止 TP（保守）
  - TP 为挂单：bar.high >= 止盈价 按止盈价成交（maker）
  - SL 触发按触发价 + 滑点以 taker 成交
  - 资金费：逐结算事件对未平仓名义价值收付（perp 数据），或按均值漂移（股票数据）
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from dataclasses import dataclass, field


# ---------------- 指标 ----------------

def rsi_wilder(close: np.ndarray, n: int = 14) -> np.ndarray:
    delta = np.diff(close, prepend=close[0])
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    ag = np.full_like(close, np.nan)
    al = np.full_like(close, np.nan)
    if len(close) <= n:
        return np.full_like(close, np.nan)
    ag[n] = gain[1:n + 1].mean()
    al[n] = loss[1:n + 1].mean()
    for i in range(n + 1, len(close)):
        ag[i] = (ag[i - 1] * (n - 1) + gain[i]) / n
        al[i] = (al[i - 1] * (n - 1) + loss[i]) / n
    rs = ag / np.where(al == 0, np.nan, al)
    out = 100 - 100 / (1 + rs)
    out[np.isnan(out) & ~np.isnan(ag)] = 100.0  # al==0 -> RSI 100
    return out


def ema(x: np.ndarray, n: int) -> np.ndarray:
    a = 2.0 / (n + 1)
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        out[i] = a * x[i] + (1 - a) * out[i - 1]
    return out


def macd_cross_up(close: np.ndarray, fast=12, slow=26, sig=9) -> np.ndarray:
    m = ema(close, fast) - ema(close, slow)
    s = ema(m, sig)
    diff = m - s
    cross = (diff > 0) & (np.roll(diff, 1) <= 0)
    cross[:slow + sig] = False
    return cross


def td_buy_setup(close: np.ndarray) -> np.ndarray:
    """TD Sequential 买入结构：连续 9 根 close < close[4]，第 9 根发信号"""
    n = len(close)
    sig = np.zeros(n, dtype=bool)
    cnt = 0
    for i in range(n):
        if i >= 4 and close[i] < close[i - 4]:
            cnt += 1
        else:
            cnt = 0
        if cnt == 9:
            sig[i] = True
            cnt = 0
    return sig


def td13_buy_countdown(close: np.ndarray, low: np.ndarray) -> np.ndarray:
    """简化 TD13：完成买入结构后，统计 close <= low[2] 的 K 线数到 13 发信号"""
    n = len(close)
    sig = np.zeros(n, dtype=bool)
    setup = td_buy_setup(close)
    counting = False
    cnt = 0
    for i in range(n):
        if setup[i]:
            counting, cnt = True, 0
        if counting and i >= 2 and close[i] <= low[i - 2]:
            cnt += 1
            if cnt == 13:
                sig[i] = True
                counting = False
    return sig


def rsi_cross_below(close: np.ndarray, n: int, thr: float) -> np.ndarray:
    r = rsi_wilder(close, n)
    prev = np.roll(r, 1)
    sig = (r < thr) & (prev >= thr)
    sig[:n + 1] = False
    return sig


def rsi_cross_above(close: np.ndarray, n: int, thr: float) -> np.ndarray:
    """RSI 从下方回升穿越阈值（先跌破再收复才触发）"""
    r = rsi_wilder(close, n)
    prev = np.roll(r, 1)
    sig = (r > thr) & (prev <= thr)
    sig[:n + 1] = False
    return sig


START_CONDS = ("instant", "rsi_dip", "rsi_rec", "macd", "td9", "td13", "td9_rsi", "macd_rsi")


def build_start_signal(df: pd.DataFrame, cfg: "DCAConfig") -> np.ndarray:
    c = df["close"].to_numpy(float)
    l = df["low"].to_numpy(float)
    if cfg.start == "instant":
        return np.ones(len(c), dtype=bool)
    if cfg.start == "rsi_dip":
        return rsi_cross_below(c, cfg.rsi_len, cfg.rsi_thr)
    if cfg.start == "rsi_rec":
        return rsi_cross_above(c, cfg.rsi_len, cfg.rsi_thr)
    if cfg.start == "macd":
        return macd_cross_up(c)
    if cfg.start == "td9":
        return td_buy_setup(c)
    if cfg.start == "td13":
        return td13_buy_countdown(c, l)
    if cfg.start == "td9_rsi":  # TD9 且 RSI 处于低位（阈值内）
        r = rsi_wilder(c, cfg.rsi_len)
        return td_buy_setup(c) & (r < cfg.rsi_thr + 10)
    if cfg.start == "macd_rsi":
        r = rsi_wilder(c, cfg.rsi_len)
        return macd_cross_up(c) & (r < 50)
    raise ValueError(cfg.start)


# ---------------- 配置与结果 ----------------

@dataclass
class DCAConfig:
    bo_usd: float = 10.0          # 首单保证金
    so_usd: float = 10.0          # 首个加仓单保证金
    max_so: int = 5               # 最大加仓次数
    vol_scale: float = 1.0        # 加仓金额倍数
    price_dev: float = 0.01       # 首层加仓价差（比例）
    step_scale: float = 1.0      # 加仓价差倍数
    tp_pct: float = 0.015         # 均价止盈
    sl_pct: float | None = None   # 均价止损（None 不设）
    leverage: float = 3.0
    start: str = "rsi_dip"
    rsi_len: int = 14
    rsi_thr: float = 30.0
    cooldown_bars: int = 0
    maker_fee: float = 0.0002
    taker_fee: float = 0.0005
    slippage: float = 0.0005      # SL 市价滑点
    maint_margin: float = 0.005   # 维持保证金率（近似）
    label: str = ""

    def capital_required(self) -> float:
        so = sum(self.so_usd * self.vol_scale ** k for k in range(self.max_so))
        return self.bo_usd + so

    def ladder(self, entry: float):
        """返回 (各档触发价, 各档保证金)"""
        prices, sizes = [], []
        cum_dev = 0.0
        for k in range(self.max_so):
            cum_dev += self.price_dev * (self.step_scale ** k)
            prices.append(entry * (1 - cum_dev))
            sizes.append(self.so_usd * self.vol_scale ** k)
        return prices, sizes


@dataclass
class Deal:
    open_i: int
    close_i: int = -1
    entry: float = 0.0
    avg: float = 0.0
    qty: float = 0.0
    so_used: int = 0
    pnl: float = 0.0          # 净利（含费用与资金费）
    fees: float = 0.0
    funding: float = 0.0
    mfd: float = 0.0          # 最大浮亏（占用保证金的比例，负数）
    reason: str = ""          # tp / sl / liq / eof
    fills: list = field(default_factory=list)  # 逐笔成交 (bar_i, px, qty, kind, avg_after)


@dataclass
class Result:
    cfg: DCAConfig = None
    deals: list = field(default_factory=list)
    equity: np.ndarray = None
    capital: float = 0.0
    liquidated: bool = False

    # ---- 汇总指标 ----
    def summary(self, index: pd.DatetimeIndex) -> dict:
        d = self.deals
        closed = [x for x in d if x.reason in ("tp", "sl", "liq")]
        n = len(closed)
        wins = sum(1 for x in closed if x.pnl > 0)
        pnl = sum(x.pnl for x in d)
        fees = sum(x.fees for x in d)
        funding = sum(x.funding for x in d)
        years = max((index[-1] - index[0]).total_seconds() / (365.25 * 86400), 1e-9)
        eq = self.equity
        peak = np.maximum.accumulate(eq)
        mdd = float(((eq - peak) / self.capital).min()) if len(eq) else 0.0
        durations = [(index[x.close_i] - index[x.open_i]).total_seconds() / 86400
                     for x in closed]
        bars_in_deal = sum(x.close_i - x.open_i for x in closed)
        roi = pnl / self.capital
        return {
            "label": self.cfg.label, "deals": n, "win_rate": wins / n if n else np.nan,
            "roi_pct": roi * 100, "annual_pct": ((1 + roi) ** (1 / years) - 1) * 100 if roi > -1 else -100.0,
            "pnl": pnl, "capital": self.capital,
            "mdd_pct": mdd * 100,
            "mfd_pct": min((x.mfd for x in d), default=0.0) * 100,
            "avg_days": float(np.mean(durations)) if durations else np.nan,
            "max_days": float(np.max(durations)) if durations else np.nan,
            "max_so_used": max((x.so_used for x in d), default=0),
            "fees": fees, "funding": funding,
            "exposure_pct": bars_in_deal / max(len(index), 1) * 100,
            "liq": self.liquidated,
            "sl_hits": sum(1 for x in closed if x.reason == "sl"),
            "years": years,
        }


# ---------------- 引擎 ----------------

def run_dca(df: pd.DataFrame, cfg: DCAConfig,
            funding_events: pd.Series | None = None,
            funding_drift_per_bar: float = 0.0,
            start_sig: np.ndarray | None = None) -> Result:
    """长仓 DCA 回测。df: open/high/low/close (递增时间)。
    funding_events: perp 资金费率序列（index 为结算时刻）
    funding_drift_per_bar: 股票数据用的每 bar 平均资金费近似
    start_sig: 预计算的开仓信号（网格跑批时共享，省去重复算指标）
    """
    o = df["open"].to_numpy(float)
    h = df["high"].to_numpy(float)
    l = df["low"].to_numpy(float)
    c = df["close"].to_numpy(float)
    n = len(df)
    sig = start_sig if start_sig is not None else build_start_signal(df, cfg)

    # 资金费事件 -> bar 索引（结算时刻后的第一根 bar 计费）
    fund_amt = np.zeros(n)
    if funding_events is not None and len(funding_events):
        pos = df.index.searchsorted(funding_events.index)
        for p, r in zip(pos, funding_events.to_numpy(float)):
            if 0 <= p < n:
                fund_amt[p] += r

    capital = float(cfg.capital_required())
    cash = capital
    equity = np.full(n, capital, dtype=float)
    res = Result(cfg=cfg, capital=capital)

    in_deal = False
    deal: Deal | None = None
    qty = avg = 0.0
    so_prices: list[float] = []
    so_sizes: list[float] = []
    so_next = 0
    cooldown_until = -1
    pending_open = False

    def notional():
        return qty * avg

    for i in range(n):
        # ---- 成交首单（上一根收盘信号，本根开盘成交）----
        if pending_open and not in_deal:
            entry = o[i]
            margin = cfg.bo_usd
            q = margin * cfg.leverage / entry
            fee = q * entry * cfg.taker_fee
            cash -= fee
            qty, avg = q, entry
            so_prices, so_sizes = cfg.ladder(entry)
            so_next = 0
            deal = Deal(open_i=i, entry=entry, avg=avg, qty=qty)
            deal.fees += fee
            deal.fills.append((i, entry, q, "BO", avg))
            in_deal = True
            pending_open = False

        if in_deal:
            closed_this_bar = False
            so_filled_this_bar = False
            # ---- 1) 加仓单成交（可一根内多档）----
            while so_next < len(so_prices) and l[i] <= so_prices[so_next]:
                px = so_prices[so_next]
                margin = so_sizes[so_next]
                q = margin * cfg.leverage / px
                fee = q * px * cfg.maker_fee
                cash -= fee
                avg = (qty * avg + q * px) / (qty + q)
                qty += q
                deal.fees += fee
                so_next += 1
                deal.so_used = so_next
                deal.fills.append((i, px, q, f"SO{so_next}", avg))
                so_filled_this_bar = True

            # ---- 2) 资金费（对未平仓名义价值）----
            f = 0.0
            if fund_amt[i] != 0.0:
                f += fund_amt[i] * qty * c[i]
            if funding_drift_per_bar:
                f += funding_drift_per_bar * qty * c[i]
            if f:
                cash -= f
                deal.funding += f

            # ---- 3) 浮亏与爆仓检查（用本根最低价）----
            unreal_low = qty * (l[i] - avg)
            eq_low = cash + unreal_low
            deal.mfd = min(deal.mfd, unreal_low / capital)
            if eq_low <= qty * l[i] * cfg.maint_margin:
                # 近似爆仓：以最低价强平
                px = l[i]
                fee = qty * px * cfg.taker_fee
                pnl = qty * (px - avg) - fee
                cash += pnl
                deal.fees += fee
                deal.fills.append((i, px, qty, "LIQ", avg))
                deal.pnl = cash - (capital + realized_before(res))
                deal.close_i, deal.reason = i, "liq"
                res.deals.append(deal)
                res.liquidated = True
                equity[i:] = cash
                res.equity = equity
                return res

            # ---- 4) 止损（均价的 sl_pct，需在加仓后重新计算）----
            if cfg.sl_pct is not None and not closed_this_bar:
                sl_px = avg * (1 - cfg.sl_pct)
                if l[i] <= sl_px:
                    px = sl_px * (1 - cfg.slippage)
                    fee = qty * px * cfg.taker_fee
                    cash += qty * (px - avg) - fee
                    deal.fees += fee
                    deal.fills.append((i, px, qty, "SL", avg))
                    deal.close_i, deal.reason = i, "sl"
                    finalize_deal(deal, res, cash, capital)
                    in_deal = False
                    qty = avg = 0.0
                    cooldown_until = i + cfg.cooldown_bars
                    closed_this_bar = True

            # ---- 5) 止盈（当根有 SO 成交则不允许 TP，保守）----
            if in_deal and not closed_this_bar and not so_filled_this_bar:
                tp_px = avg * (1 + cfg.tp_pct)
                if h[i] >= tp_px:
                    px = tp_px
                    fee = qty * px * cfg.maker_fee
                    cash += qty * (px - avg) - fee
                    deal.fees += fee
                    deal.fills.append((i, px, qty, "TP", avg))
                    deal.close_i, deal.reason = i, "tp"
                    finalize_deal(deal, res, cash, capital)
                    in_deal = False
                    qty = avg = 0.0
                    cooldown_until = i + cfg.cooldown_bars

        # ---- 6) 开仓信号（收盘确认，下一根成交）----
        if (not in_deal) and (not pending_open) and i >= cooldown_until and sig[i] and i + 1 < n:
            pending_open = True

        equity[i] = cash + (qty * (c[i] - avg) if in_deal else 0.0)

    # 数据结束仍持仓：按最后收盘估值（不强平，reason=eof）
    if in_deal:
        deal.close_i, deal.reason = n - 1, "eof"
        deal.pnl = qty * (c[-1] - avg) - 0.0
        res.deals.append(deal)
    res.equity = equity
    return res


def deal_margin_used(cfg: DCAConfig, so_next: int) -> float:
    return cfg.bo_usd + sum(cfg.so_usd * cfg.vol_scale ** k for k in range(so_next))


def realized_before(res: Result) -> float:
    return sum(x.pnl for x in res.deals)


def finalize_deal(deal: Deal, res: Result, cash: float, capital: float):
    deal.pnl = cash - (capital + realized_before(res))
    res.deals.append(deal)
