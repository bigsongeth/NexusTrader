# DCA 策略参数最佳实践调研笔记

> 调研时间：2026-07-08 · 用于 SAMSUNGUSDT / SKHYNIXUSDT（币安 TRADIFI_PERPETUAL，2026-06-02 上线）DCA 策略设计

## 一、DCA 机器人核心参数体系（3Commas 模型）

| 参数 | 含义 | 社区推荐范围 |
|---|---|---|
| Base Order (BO, 首单) | 开仓首单金额 | 总配额的 10–25%，Pionex 5万+ 交易统计最优 ≈18% |
| Safety Order (SO, 加仓单) | 逆向加仓单 | 首个 SO ≈ 1.0–1.2 × BO |
| Price Deviation (跌多少加仓) | 触发加仓的价差 | 加密货币 2–7%（3.5% 为平衡点）；**低波动资产需按波动率缩放** |
| Volume Scale (加仓金额倍数) | 每级 SO 金额乘数 | 1.2（保守）/ 1.5（平衡，回测胜出）/ 2.0（激进马丁） |
| Step Scale (加仓价差倍数) | 每级价差乘数 | 1.15–1.3 |
| Max Safety Orders (最大加仓次数) | 梯子深度 | 覆盖典型回撤：6–8 层≈20–35% 回撤；10–12 层≈35–50% |
| Take Profit (止盈) | 按持仓均价的整体止盈 | BTC 5–8%；**TP 越小胜率越高、周转越快**（1–2% TP → 94% 胜率、8 天平均周期；16%+ TP → 48% 胜率） |
| Stop Loss (止损) | 均价止损 | 主流资产多数不设；高风险资产 -50~-65%；**带杠杆必须设** |
| Deal Start Condition (开仓条件) | 首单过滤器 | RSI(14) < 30–45 是最常用且回测有效的过滤器，比 instant 开仓平均改善入场 4–8%；可叠加 MACD/TD 确认 |
| Cooldown (冷却) | 两笔 deal 之间的等待 | 4–72h；24h 冷却使连续亏损减少 27% |

## 二、关键公式

- **最大资金需求**：`MaxCapital = BO + SO × Σ vol_scale^i (i=0..N-1)`，必须 ≤ 单 deal 配额，否则会在最需要加仓时弹尽粮绝（最常见死法）。
- **第 k 层加仓触发价**（长仓）：`P_k = entry × (1 - dev × Σ step_scale^i)`。
- **资金效率**：闲置资金比例过高（<75% 使用率）说明梯子设计浪费。

## 三、回测方法论（3Commas 官方指南 + LedgerMind 2026）

1. 用 1m K 线，信号在 K 线收盘确认后、**下一根 K 线**成交（避免未来函数）。
2. 除 ROI 外必须看：**最大浮动回撤 MFD**（持仓期间用最低价计算的未实现亏损峰值）、MDD（权益曲线）、平均/最大持仓时长、最大动用加仓层数、手续费占利润比。
3. 危险信号：胜率 <65%、平均持仓 >60 天、MFD 超过 -55%、手续费吃掉 >25% 利润。
4. 一次只改一个参数；跨周期（牛/熊/震荡）、跨标的验证，防过拟合。
5. 杠杆警告：杠杆 DCA 失败率是现货 4 倍；若用杠杆 ≤2–3x 并加深梯子 50%。

## 四、针对本标的的特殊考量

1. **合约极新**（2026-06-02 上线），币安只有 5 周 1m 数据 → 用同一标的的韩股长历史（三星电子/SK海力士 2000–2026 日线 26 年、1h 两年）做规律验证 + 币安 1m 做贴近实盘的微观验证。
2. **资金费率是大头**：SKHYNIX 6 月单次 8h 资金费高达 +0.268%（≈0.8%/天）。做多长期扛单的隐性成本远超手续费，回测必须逐 8h 结算计入，实际策略应偏好**快周转**（小 TP、快平仓）。
3. **波动率缩放**：韩国大盘半导体股日波动 ≈2–3%（远小于山寨币）。社区的 crypto 参数（dev 3.5%）需缩放到 ≈0.8–2%；用户截图机器人的默认（dev 1%、TP 1.5%、5 层）与此吻合。
4. **交易时段错配**：perp 7×24 交易，正股只在 KRX 时段（09:00–15:30 KST）交易。周末/夜盘 perp 流动性薄、易漂移；正股数据回测天然只含交易时段，两者互补。
5. **股价复权**：三星 2018 年 50:1 拆股；yfinance auto_adjust 在 .KS 长历史上会产生负价，必须用 Adj/Close 乘法因子手工复权。

## 五、来源

- 3Commas Help Center — DCA Bot: Backtesting Guide (2026-01-14): https://help.3commas.io/en/articles/11477934-dca-bot-backtesting-guide
- LedgerMind — DCA Bot Configuration Guide 2026 (2026-04-08): https://theledgermind.com/dca-bot-configuration-guide/
- 3Commas Blog — DCA Safety Orders Calculator: https://3commas.io/blog/dca-safety-orders-calculator
- Gainium DCA 计算器: https://gainium.io/tools/dca-calculator
- 数据源：data.binance.vision（官方历史数据）、fapi.binance.com（合约规格/资金费）、Yahoo Finance（005930.KS / 000660.KS）
