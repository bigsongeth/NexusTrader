"""DCA 模拟盘（NexusTrader Mock 撮合 + 币安实时行情）

策略：回测冠军 "A-RSI稳健型"
  开仓: 5m RSI(14) 向下穿过 30
  加仓: 8 层, 首层价差 1%, 价差×1.4 递增, 金额×1.5 递增 (首单/加仓单保证金 10 USDT, 3x)
  止盈: 持仓均价 +2.5% 全平;  无止损;  冷却 2 小时
  标的: SKHYNIXUSDT-PERP.BINANCE / SAMSUNGUSDT-PERP.BINANCE

模拟撮合按 bookL1 中间价成交(taker 0.05%)，不含资金费(实盘会另有资金费成本)。
状态持久化于 paper_state.json，交易记录 paper_trades.csv，心跳 paper_status.json。
"""
import json
import os
import time
from decimal import Decimal

import numpy as np
import requests

from nexustrader.config import (
    Config, PublicConnectorConfig, BasicConfig, MockConnectorConfig,
)
from nexustrader.strategy import Strategy
from nexustrader.constants import ExchangeType, KlineInterval, OrderSide, OrderType, settings
from nexustrader.exchange import BinanceAccountType
from nexustrader.schema import BookL1, Kline
from nexustrader.engine import Engine

HERE = os.path.dirname(os.path.abspath(__file__))
STATE_F = os.path.join(HERE, "paper_state.json")
TRADES_F = os.path.join(HERE, "paper_trades.csv")
STATUS_F = os.path.join(HERE, "paper_status.json")

SYMBOLS = ["SKHYNIXUSDT-PERP.BINANCE", "MUUSDT-PERP.BINANCE"]
RAW = {"SKHYNIXUSDT-PERP.BINANCE": "SKHYNIXUSDT", "MUUSDT-PERP.BINANCE": "MUUSDT",
       "SAMSUNGUSDT-PERP.BINANCE": "SAMSUNGUSDT"}

# ---- 冠军参数（perp 5m 档）----
P = dict(
    bo_usd=10.0, so_usd=10.0, max_so=8, vol_scale=1.5,
    price_dev=0.01, step_scale=1.4, tp_pct=0.025,
    leverage=3.0, rsi_len=14, rsi_thr=30.0, cooldown_sec=2 * 3600,
)
QTY_STEP = Decimal("0.01")


def ladder(entry: float):
    prices, sizes = [], []
    cum = 0.0
    for k in range(P["max_so"]):
        cum += P["price_dev"] * (P["step_scale"] ** k)
        prices.append(entry * (1 - cum))
        sizes.append(P["so_usd"] * P["vol_scale"] ** k)
    return prices, sizes


def rsi_last(closes, n=14):
    c = np.asarray(closes, float)
    if len(c) < n + 2:
        return None
    d = np.diff(c)
    g = np.where(d > 0, d, 0.0)
    ls = np.where(d < 0, -d, 0.0)
    ag, al = g[:n].mean(), ls[:n].mean()
    for i in range(n, len(d)):
        ag = (ag * (n - 1) + g[i]) / n
        al = (al * (n - 1) + ls[i]) / n
    if al == 0:
        return 100.0
    return 100 - 100 / (1 + ag / al)


class DcaPaper(Strategy):
    def __init__(self):
        super().__init__()
        self.st = {s: dict(state="flat", avg=0.0, qty=0.0, so_next=0,
                           so_prices=[], so_sizes=[], entry=0.0, margin_used=0.0,
                           cooldown_until=0.0, deal_id=0, opened_at=0.0,
                           prev_rsi=None, closes=[]) for s in SYMBOLS}
        self._load()

    # ---------- 持久化 ----------
    def _load(self):
        self.retire = {}  # 被移出组合但仍有在途仓位的标的 -> 首个行情 tick 市价平掉
        if os.path.exists(STATE_F):
            try:
                saved = json.load(open(STATE_F))
                for s in SYMBOLS:
                    if s in saved:
                        self.st[s].update(saved[s])
                for s, d in saved.items():
                    if s not in SYMBOLS and d.get("state") == "in_deal" and d.get("qty", 0) > 0:
                        self.retire[s] = d
                print(f"[paper] state restored from {STATE_F}, retiring: {list(self.retire)}")
            except Exception as e:
                print(f"[paper] state restore failed: {e}")

    def _save(self):
        tmp = STATE_F + ".tmp"
        slim = {s: {k: v for k, v in d.items() if k != "closes"} for s, d in self.st.items()}
        with open(tmp, "w") as f:
            json.dump(slim, f, indent=1)
        os.replace(tmp, STATE_F)

    def _trade(self, sym, action, px, qty, note=""):
        new = not os.path.exists(TRADES_F)
        with open(TRADES_F, "a") as f:
            if new:
                f.write("ts,symbol,deal_id,action,price,qty,avg,so_next,note\n")
            d = self.st[sym]
            f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{sym},{d['deal_id']},{action},"
                    f"{px:.2f},{qty},{d['avg']:.2f},{d['so_next']},{note}\n")
        self.log.info(f"[DCA] {sym} {action} px={px:.2f} qty={qty} avg={self.st[sym]['avg']:.2f} note={note}")

    # ---------- 生命周期 ----------
    def on_start(self):
        self._warmup()
        self.subscribe_bookl1(symbols=SYMBOLS + list(self.retire))
        self.subscribe_kline(symbols=SYMBOLS, interval=KlineInterval.MINUTE_5)
        self.schedule(func=self._heartbeat, trigger="interval", seconds=60)
        self.log.info(f"[DCA] paper trader started params={P}")

    def _warmup(self):
        """REST 预热 5m 收盘序列，RSI 立即可用"""
        for s in SYMBOLS:
            try:
                r = requests.get("https://fapi.binance.com/fapi/v1/klines",
                                 params={"symbol": RAW[s], "interval": "5m", "limit": 150},
                                 timeout=15)
                rows = r.json()
                closes = [float(x[4]) for x in rows[:-1]]  # 去掉未收盘的最后一根
                self.st[s]["closes"] = closes[-120:]
                self.st[s]["prev_rsi"] = rsi_last(self.st[s]["closes"], P["rsi_len"])
                self.log.info(f"[DCA] warmup {s}: {len(closes)} bars rsi={self.st[s]['prev_rsi']:.1f}")
            except Exception as e:
                self.log.error(f"[DCA] warmup failed {s}: {e} (将随行情逐步累积)")

    # ---------- 行情回调 ----------
    def on_kline(self, kline: Kline):
        if not kline.confirm or kline.interval != KlineInterval.MINUTE_5:
            return
        s = kline.symbol
        if s not in self.st:
            return
        d = self.st[s]
        d["closes"].append(float(kline.close))
        d["closes"] = d["closes"][-200:]
        rsi = rsi_last(d["closes"], P["rsi_len"])
        prev = d["prev_rsi"]
        d["prev_rsi"] = rsi
        if rsi is None or prev is None:
            return
        # 开仓：RSI 向下穿过阈值
        if (d["state"] == "flat" and time.time() >= d["cooldown_until"]
                and prev >= P["rsi_thr"] > rsi):
            self._open_deal(s)

    def on_bookl1(self, bookl1: BookL1):
        s = bookl1.symbol
        if s in self.retire:  # 退役标的：市价全平后不再交易
            d = self.retire.pop(s)
            q = Decimal(str(d["qty"])).quantize(QTY_STEP)
            self.create_order(symbol=s, side=OrderSide.SELL, type=OrderType.MARKET, amount=q,
                              reduce_only=True, account_type=BinanceAccountType.LINEAR_MOCK)
            pnl = d["qty"] * (bookl1.mid - d["avg"])
            with open(TRADES_F, "a") as f:
                f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')},{s},{d['deal_id']},RETIRE,"
                        f"{bookl1.mid:.2f},{q},{d['avg']:.2f},{d['so_next']},pnl≈{pnl:.2f}U 移出组合平仓\n")
            self.log.info(f"[DCA] {s} RETIRE close qty={q} px={bookl1.mid:.2f} pnl≈{pnl:.2f}U")
            return
        d = self.st.get(s)
        if not d or d["state"] != "in_deal":
            return
        mid = bookl1.mid
        # 加仓
        while d["so_next"] < len(d["so_prices"]) and mid <= d["so_prices"][d["so_next"]]:
            self._fill_so(s, mid)
        # 止盈
        if d["qty"] > 0 and mid >= d["avg"] * (1 + P["tp_pct"]):
            self._close_deal(s, mid)

    # ---------- 交易动作 ----------
    def _qty_for(self, margin, px):
        q = Decimal(str(margin * P["leverage"] / px)).quantize(QTY_STEP)
        return max(q, QTY_STEP)

    def _open_deal(self, s):
        book = self.cache.bookl1(s)
        if not book:
            return
        px = book.mid
        d = self.st[s]
        q = self._qty_for(P["bo_usd"], px)
        self.create_order(symbol=s, side=OrderSide.BUY, type=OrderType.MARKET, amount=q,
                          account_type=BinanceAccountType.LINEAR_MOCK)
        d.update(state="in_deal", entry=px, avg=px, qty=float(q), so_next=0,
                 margin_used=P["bo_usd"], deal_id=d["deal_id"] + 1, opened_at=time.time())
        pr, sz = ladder(px)
        d["so_prices"], d["so_sizes"] = pr, sz
        self._trade(s, "OPEN", px, q, f"rsi_dip<{P['rsi_thr']}")
        self._save()

    def _fill_so(self, s, mid):
        d = self.st[s]
        k = d["so_next"]
        margin = d["so_sizes"][k]
        px = mid
        q = self._qty_for(margin, px)
        self.create_order(symbol=s, side=OrderSide.BUY, type=OrderType.MARKET, amount=q,
                          account_type=BinanceAccountType.LINEAR_MOCK)
        tot = d["qty"] + float(q)
        d["avg"] = (d["avg"] * d["qty"] + px * float(q)) / tot
        d["qty"] = tot
        d["so_next"] = k + 1
        d["margin_used"] += margin
        self._trade(s, f"SO{k+1}", px, q, f"level={d['so_prices'][k]:.2f}")
        self._save()

    def _close_deal(self, s, mid):
        d = self.st[s]
        q = Decimal(str(d["qty"])).quantize(QTY_STEP)
        self.create_order(symbol=s, side=OrderSide.SELL, type=OrderType.MARKET, amount=q,
                          reduce_only=True, account_type=BinanceAccountType.LINEAR_MOCK)
        pnl = d["qty"] * (mid - d["avg"])
        self._trade(s, "TP", mid, q, f"pnl≈{pnl:.2f}U dur={(time.time()-d['opened_at'])/3600:.1f}h")
        d.update(state="flat", avg=0.0, qty=0.0, so_next=0, so_prices=[], so_sizes=[],
                 margin_used=0.0, cooldown_until=time.time() + P["cooldown_sec"])
        self._save()

    # ---------- 心跳 ----------
    def _heartbeat(self):
        out = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), "symbols": {}}
        for s in SYMBOLS:
            d = self.st[s]
            book = self.cache.bookl1(s)
            mid = book.mid if book else None
            upnl = d["qty"] * (mid - d["avg"]) if (mid and d["state"] == "in_deal") else 0.0
            out["symbols"][s] = dict(
                state=d["state"], mid=mid, avg=round(d["avg"], 2), qty=d["qty"],
                so_used=d["so_next"], deal_id=d["deal_id"], upnl=round(upnl, 3),
                rsi=round(d["prev_rsi"], 1) if d["prev_rsi"] else None,
                next_so=round(d["so_prices"][d["so_next"]], 2)
                if d["state"] == "in_deal" and d["so_next"] < len(d["so_prices"]) else None,
                tp=round(d["avg"] * (1 + P["tp_pct"]), 2) if d["state"] == "in_deal" else None,
            )
        tmp = STATUS_F + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)
        os.replace(tmp, STATUS_F)
        self.log.info(f"[DCA] heartbeat {json.dumps(out['symbols'], ensure_ascii=False)}")


config = Config(
    strategy_id="dca_paper_skhynix_samsung",
    user_id="bigsong",
    strategy=DcaPaper(),
    basic_config={
        ExchangeType.BINANCE: BasicConfig(testnet=False)
    },
    public_conn_config={
        ExchangeType.BINANCE: [
            PublicConnectorConfig(account_type=BinanceAccountType.USD_M_FUTURE)
        ]
    },
    private_conn_config={
        ExchangeType.BINANCE: [
            MockConnectorConfig(
                account_type=BinanceAccountType.LINEAR_MOCK,
                initial_balance={"USDT": 10_000},
                quote_currency="USDT",
                fee_rate=0.0005,
                leverage=3.0,
                update_interval=20,
                overwrite_balance=False,
            )
        ]
    },
)

if __name__ == "__main__":
    engine = Engine(config)
    try:
        engine.start()
    finally:
        engine.dispose()
