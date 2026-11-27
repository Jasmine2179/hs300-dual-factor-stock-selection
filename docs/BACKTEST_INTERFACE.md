# 回测引擎接口说明（BACKTEST_INTERFACE）

> **C 成员交付** · `backtest.py` **v1.0.0**
> 本文档说明回测引擎的职责边界、口径决策、核心函数签名与输入输出，
> 是 D（绩效分析）、E（主控集成）对接 C 模块的依据，与 A 的《STRATEGY_INTERFACE》§6、
> B 的《DATA_SOURCE》§4 不冲突。更新日期：2026-11-26

---

## 0. 一句话理解

C 负责"把信号变成交易、把交易变成净值"：接收 B 的执行行情与 A 的交易信号，
在 T+1 开盘模拟撮合（先卖后买），处理涨跌停、停牌、T+1、整手、费率、滑点，
逐日记账并输出**净值曲线、交易记录、拒单记录**。C 不产生任何选股信号——
所有 BUY/HOLD/SELL 都调用 A 的 `generate_signals()`，绝不另写第二套买卖规则。

```
B: data_loader.py ──► MarketData + ExecutionData ──► C: backtest.py ──► 净值/交易记录 ──► D: metrics.py
                                                        │
                                                        └── 逐调仓日回传实际持仓 ──► A: strategy.py
```

---

## 1. 职责边界

| 环节 | 负责方 | 说明 |
|---|---|---|
| 选股信号 | A | 因子、排名、买/持/卖意图、目标权重 |
| 成交判定 | **C** | 次日开盘价、涨跌停、停牌、T+1、整手、现金 |
| 持仓记账 | **C** | 实际持仓、成本、现金余额、成交失败处理与回传 |
| 指标计算 | D | 年化收益、夏普、最大回撤（C 只提供原始净值，不重复算指标） |
| 主控 | E | 串联调用、参数传入、结果输出 |

---

## 2. 执行规则（引擎的"交易制度"设定）

| 规则 | 实现 | 说明 |
|---|---|---|
| 成交时点 | T+1 开盘 | 信号日 T 收盘出信号，下一交易日开盘撮合 |
| 执行顺序 | SELL → BUY → HOLD | 引擎内部按 `ACTION_PRIORITY` 再排序一次（防御性，不依赖上游排序） |
| 买入预算 | `trade_weight × T日收盘总权益` | **不写死 10%**；`trade_weight` 为 NaN 一律不交易（HOLD 禁止再平衡） |
| 整手取整 | `floor(预算/价格/100)×100` | 不足一手 → 拒单留现金 |
| 现金不足 | 整单跳过 | 不做部分成交（契约 §6：这笔钱留作现金） |
| 涨停/跌停 | 以开盘价判定 | 开盘 ≥ 涨停价买不进；开盘 ≤ 跌停价卖不出（涨跌停价由 B 提供） |
| 停牌 | 不可成交 | 卖出失败**保留持仓**，下一调仓日经 `holdings_by_date` 回传再试；不做日内顺延 |
| T+1 | 买入当日禁卖 | 引擎记录每只股票的买入日，同日卖出直接拒单 |
| 费用 | 佣金万2.5（最低5元）+ 印花税（仅卖出，2023-08-28 起 0.05%）+ 过户费万0.1 | 全部可在 `BacktestConfig` 调整 |
| 滑点 | 0.1%，买入上浮/卖出下浮 | 开盘价撮合的保守冲击成本 |

## 3. 估值口径（C 的关键决策，回应 B 的 DATA_SOURCE §8 第 3 条）

> **成交与现金用不复权价格（真实钱），持仓估值用"账面价值法"：**
> 1. 买入成交当日：账面价值 = 股数 × 当日不复权收盘价；
> 2. 此后逐日：账面价值 ×= 后复权收盘价(t) / 后复权收盘价(最近有效日)；
> 3. 停牌/缺数据日：账面价值冻结，不造数。

理由：不复权收盘价在除权日跳空会让净值凭空下跌；后复权价比率是含分红再投资的
真实日收益率，用它滚动估值可做到**除权日净值不跳空、跨停牌复牌不丢收益、
净值比例完全正确**（绝对值有常数缩放，不影响收益率与 D 的全部指标）。

---

## 4. 核心函数与输入输出（对接速查表）

### 4.1 便捷入口

```python
run_backtest(market, execution, config=None, strategy_config=None,
             initial_holdings=None) -> BacktestResult
```
一键回测。`market` 必须是 A 契约的 `MarketData`；`execution` 是 B 的
`ExecutionData`（或任何含七个同名字段的对象，便于测试解耦）。

### 4.2 类与函数清单

| 函数 / 类 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `BacktestConfig` | 资金、费率、滑点、整手等 | 冻结的配置对象 | 构造时校验；`stamp_tax(date)` 按日期返回印花税率 |
| `BacktestEngine(market, execution, config, strategy_config)` | MarketData + ExecutionData | 引擎实例 | 构造时执行 `validate_execution_data` 全量校验 |
| `BacktestEngine.run(initial_holdings)` | 初始持仓名单（可选） | `BacktestResult` | 主流程：逐调仓日闭环 + 逐日估值 |
| `BacktestEngine._signals_for(date, holdings, factors)` | 调仓日、实际持仓、因子面板 | 当日信号表 | 实际持仓模式：`start=end=T`，`holdings_by_date={T: 持仓}` |
| `BacktestEngine._do_sell(...)` | 信号行 + 账本 | 一行交易记录 | 卖出撮合；失败保留持仓并如实记拒单 |
| `BacktestEngine._do_buy(...)` | 信号行 + 账本 + T日权益 | 一行交易记录 | 买入撮合；预算 = `trade_weight × 权益` |
| `execute_sell(date, signal_date, symbol, shares, execution, config)` | 执行日、股数、行情、配置 | 交易记录 dict | 单笔卖出：开盘价×(1−滑点)，扣佣金+印花税+过户费 |
| `execute_buy(date, signal_date, symbol, budget, cash, execution, config)` | 执行日、预算、可用现金、行情、配置 | 交易记录 dict | 单笔买入：整手取整、现金检查、涨停检查 |
| `validate_execution_data(execution, market)` | ExecutionData + MarketData | None（不合法抛 ValueError） | 七张矩阵逐日逐列对齐校验、价格/布尔合法性 |
| `_Portfolio`（内部类） | 初始资金 | 现金/持股/账面价值账本 | `holdings`（实际持仓）、`total_equity()`、`mark_all()` 逐日估值 |
| `BacktestResult` | — | 见 4.3 | 全部输出结构 |

### 4.3 输出结构 `BacktestResult`（D / E 消费）

| 字段 | 类型 | 含义 |
|---|---|---|
| `nav` | Series（index=交易日） | 组合净值，首日=1.0，覆盖全部交易日、无 NaN |
| `equity_curve` | DataFrame（date/cash/market_value/total_equity/nav） | 逐日现金、持仓市值、总权益、净值 |
| `trades` | DataFrame，列见 `TRADE_COLUMNS`（14 列） | 全部**成交**记录：成交价、股数、各项费用、净现金流 |
| `rejected` | DataFrame，同列 | 全部**拒单**记录，`reject_reason` 注明原因 |
| `holdings_history` | dict{调仓日: 持仓集合} | 回传给策略的实际持仓轨迹 |
| `daily_shares` | dict{交易日: {股票: 股数}} | 逐日持仓明细（抽查/审计用） |
| `rebalance_dates` | List[Timestamp] | 实际处理的调仓日 |
| `warnings` | List[str] | 口径提示（如末日信号无法执行） |
| `summary` | dict | 期末权益、成交/拒单统计、费用合计、拒单原因分布 |

`TRADE_COLUMNS`（trades / rejected 共用）：
`signal_date, exec_date, symbol, side, status(FILLED/REJECTED), shares, exec_price,
gross_amount, commission, stamp_tax, transfer_fee, net_cash, signal_reason, reject_reason`

---

## 5. 拒单原因一览（`reject_reason`）

| 原因 | 触发条件 | 后续处理 |
|---|---|---|
| `suspended` | 执行日停牌 | 卖出失败保留持仓，下个调仓日再试 |
| `limit_up_cannot_buy` | 开盘价 ≥ 涨停价 | 资金留作现金 |
| `limit_down_cannot_sell` | 开盘价 ≤ 跌停价 | 保留持仓 |
| `no_open_price` / `missing_limit_price` | 开盘价或涨跌停价缺失 | 同停牌处理（保守） |
| `less_than_one_lot` | 预算不足一手 | 资金留作现金 |
| `insufficient_cash` | 整手成本+费用 > 可用现金 | 整单跳过，不做部分成交 |
| `no_trade_weight` | `trade_weight` 为 NaN/≤0（HOLD） | 不交易（这是正确行为，不是错误） |
| `already_holding` | BUY 信号但已持有 | 防御性拒单 |
| `no_position` | SELL 信号但无持仓 | 防御性拒单，绝不假装成交 |
| `t_plus_1_restriction` | 买入当日试图卖出 | 保留持仓 |
| `non_positive_budget` | 预算 ≤ 0 | 资金留作现金 |

---

## 6. 交付物清单与测试

| 文件 | 说明 | 状态 |
|---|---|---|
| `backtest.py` v1.0.0 | 回测引擎主模块 | ✅ 30 项测试通过 |
| `tests/test_backtest.py` | 单元测试（人工构造数据，无网络） | ✅ 30 项 |
| `demo_run.py` | 合成行情端到端演示（含停牌/涨停事件注入） | ✅ 可复跑 |
| `data/output_c/nav_curve.csv` 等 | 演示输出：净值、成交、拒单、持仓轨迹、summary | ✅ 已生成 |

```bash
cd quant_system
python -m pytest tests/ -v          # 全组 119 项（A 56 + B 33 + C 30）全部通过
python demo_run.py                  # 端到端演示：108 笔成交、21 笔拒单（含三类原因）
```

演示结果摘要（480 交易日、80 只合成股票、初始资金 100 万）：
期末总权益 1,175,796；总佣金 2,853.54、印花税 5,260.64、过户费 114.14；
拒单 21 笔（停牌 10、涨停 1、现金不足 10）——三类执行规则均被真实触发。

---

## 7. 尚未完成 / 待确认事项（如实说明）

1. **真实数据端到端联调未做**（沙箱无法连接 baostock）：真实数据只需在
   `demo_run.py` 中把 `make_synthetic_data()` 换成 `data_loader.load_market_data()`，
   引擎代码无需改动；
2. **盘中触及涨跌停**按"开盘价判定"近似处理（只在开盘撮合），答辩可如实说明；
3. **新股上市首日无涨跌幅限制、除权日涨跌停基准**（B 的 DATA_SOURCE §8 第 2 条）：
   当前统一按 B 提供的 `limit_up/limit_down` 判定，如遇个别失真可在拒单原因中排查；
4. **过户费/印花税率的历史变化**采用现行简化口径（2023-08-28 印花税减半已实现），
   更早年份的历史税率差异未逐段还原；
5. **HOLD 拒单（`no_trade_weight`）不计入"异常拒单"**：这是契约要求的正确行为，
   D 统计拒单率时应排除该类。

---

## 8. AI 辅助开发说明（按作业要求如实声明）

本模块在 WorkBuddy 智能体辅助下开发：执行规则依据 A 的《STRATEGY_INTERFACE》§6、
《沪深双因子动态选股策略说明书》§7-9 与 B 的《DATA_SOURCE》§4；费率与印花税日期
来自交易所公开制度。撮合逻辑、账面价值估值法、逐调仓日闭环由本人理解并验收，
30 项测试全部可复跑、可用纸笔验算（先卖后买、整手、最低佣金、印花税切换、
滑点方向、停牌/涨跌停拒单、持仓回传、现金守恒、除权口径、T+1）。
