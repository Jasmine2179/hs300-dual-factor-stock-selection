# 策略模块接口说明（STRATEGY_INTERFACE）

> **A 成员交付** · `strategy.py` **v2.1.0**
> 本文档是 A（策略）与 B（数据）、C（回测）、D（指标）、E（主控）之间的**唯一接口契约**。
> 更新日期：2026-11-23（第二轮审查后同步）

---

## 0. 项目现状（请先读）

本轮审查时，我手上只有 `strategy.py`、`STRATEGY_INTERFACE.md`、`STRATEGY_MODIFICATION_REPORT.md` 三份资料。
**其他成员的模块（`data_loader.py`、`backtest.py`、`metrics.py`、`visualization.py`、`main.py`）都没有提供，因此也没有被验证。**

所以：
- 本文档**只是契约**，不代表"集成已经完成"；
- 下面任何"C 应该如何处理"的描述，都是 A 对 C 的**期望**，需要 C 确认后再落地；
- 如果 C 的实现与本文档不同，请先协商改文档，**不要各写一套**。

---

## 1. 职责边界（A 与 C 的分工）

```
B: data_loader.py ──► MarketData ──► A: strategy.py ──► 信号表 ──► C: backtest.py
                                                          │
                                                          └──► D: metrics.py / E: main.py
```

| 环节 | 负责方 | 具体内容 |
|---|---|---|
| 选股 | **A** | 算因子、排名、决定买/持/卖、给出目标权重 |
| 成交 | **C** | 次日开盘价、T+1、涨跌停、停牌顺延、100 股整手、手续费、滑点 |
| 持仓记账 | **C** | 实际持仓、成本、现金余额、成交失败处理 |
| 指标 | D | 年化、夏普、回撤等 |
| 主控 | E | 串联调用、参数传入、结果输出 |

**A 绝对不做的事**：
- 不读取下一交易日的开盘价；
- 不判断某只股票明天会不会涨停/停牌；
- 不假设任何委托一定成交。

**C 绝对不要做的事**：
- 不要用 `T+1` 的数据回改 `T` 日的信号；
- 不要把"停牌/涨停导致没成交"解释成"策略没发信号"；
- 不要对 `HOLD` 做再平衡（见 §3.3）。

---

## 2. 输入契约（B 成员需要提供）

```python
@dataclass
class MarketData:
    close:       pd.DataFrame      # index=交易日, columns=股票代码, 值=后复权收盘价
    index_close: pd.Series         # index=交易日, 值=沪深300指数收盘价
    membership:  pd.DataFrame      # index=交易日, columns=股票代码, 值=bool
    calendar:    pd.DatetimeIndex  # 交易日历
```

### 2.1 逐字段硬性要求

| 字段 | 要求 |
|---|---|
| `close` | 行=交易日；列=股票代码（**不可重复**）；值=**后复权**收盘价；停牌/未上市填 `NaN`；**不可填 0 或负数**；不可有 `inf` |
| `index_close` | 与 `calendar` 完全一致；无 NaN；全部为正数 |
| `membership` | 与 `close` 同形、**列与列序完全一致**；只能是 `bool` 或 `0/1`；**不允许 NaN** |
| `calendar` | 升序、唯一、**无时区**（naive DatetimeIndex） |

### 2.2 `membership` 的两个硬约束（会直接报错）

**（1）不允许 NaN**

pandas 里 `np.nan` 转 bool 会得到 `True`：

```python
pd.Series([np.nan, 0.0, 1.0]).astype(bool).tolist()   # → [True, False, True]
```

若不拦住，"未知成分股状态"会被当成"是成分股"，静默选出不该选的股票。
现在 `membership` 含 NaN 会直接抛 `ValueError`，并指出首个缺失日期。

**（2）必须按 as-of 规则展开成"每日矩阵"**

数据源通常只有若干时点快照。展开规则必须是：

> 快照日期 D 的名单，对 `[D, 下一个快照)` 区间内的交易日有效。
> 即 t 日的成分股 = **日期 ≤ t 的最近一个快照**的名单。

**用后面的快照去补前面的日期 = 未来函数。**

B 可以直接用本模块提供的工具函数：

```python
from strategy import build_membership_from_snapshots

membership = build_membership_from_snapshots(
    snapshots,                 # DataFrame，至少含 "date"、"symbol" 两列（长表）
    calendar,                  # 目标交易日历
    columns=close.columns,     # ★ 强烈建议传：把输出列对齐到行情矩阵，避免代码格式不一致
)
```

- 传 `columns` 时：输出列与 `close.columns` **完全一致**（顺序也一致），
  快照里没出现过的股票填 `False`；
- 若快照代码与目标列**完全对不上**（例如 `000001` vs `000001.SZ`），会直接报错并给出示例；
- 部分对不上时，会发 `RuntimeWarning` 提示数量。

### 2.3 复权（会造成未来函数）

必须传**后复权**。前复权会在每次分红后改写全部历史价格，
使"过去 250 天的收益"随未来是否分红而变化 → 未来函数。

---

## 3. 输出契约（C / D / E 消费）

| 列名 | 类型 | 含义 |
|---|---|---|
| `signal_date` | datetime64 | 信号日期（该日**收盘后**生成，次日开盘执行） |
| `symbol` | 与输入同类型 | 股票代码，与 `close.columns` 完全一致 |
| `rs250_skip20` | float64 | 12-1 长期相对动量原始值 |
| `rev20` | float64 | 短期相对反转原始值（= −RS20） |
| `rank_momentum` | float64 | 动量在当日有效池内的百分位排名 (0,1] |
| `rank_reversal` | float64 | 反转的百分位排名 (0,1] |
| `score` | float64 | 综合评分 = 0.8×rank_momentum + 0.2×rank_reversal |
| `rank` | float64 | 综合评分名次（1 = 最好；未入池为 NaN） |
| `action` | str | `BUY` / `HOLD` / `SELL` / `NO_ACTION` |
| `target_weight` | float64 | 目标组合中的等权权重（**展示用**，见 §3.3） |
| `trade_weight` | float64 | 本次需要交易到的权重（**执行用**，见 §3.3） |
| `reason` | str | 信号原因（见 §3.2） |

### 3.1 `action` 语义与**执行顺序**

| action | 含义 | C 应该做什么 |
|---|---|---|
| `SELL` | 退出意图 | 次日开盘尝试卖出**全部**股数 |
| `BUY` | 新开仓意图 | 次日开盘买入，金额 = `trade_weight × T 日收盘总权益` |
| `HOLD` | 保留在目标组合 | **完全不交易**（不再平衡） |
| `NO_ACTION` | 保留值 | 当前实现不会产生 |

**同一调仓日内，信号表的行顺序固定为 `SELL → BUY → HOLD`。**

这个顺序由模块常量 `ACTION_PRIORITY` 决定，不要依赖字符串字典序
（字典序是 `BUY < HOLD < SELL`，会把卖出排到最后，正好相反）。

**为什么必须 SELL 在前**：买入需要现金。同一天既卖又买时，必须先卖出拿到钱，
再用这笔钱买入，否则会因现金不足而买不进，回测结果与真实交易不符。

C 的处理建议：

```python
day = signals[signals["signal_date"] == T]     # 已按 SELL→BUY→HOLD 排好
for row in day.itertuples():
    if row.action == "SELL":  ...              # 第 1 步
    elif row.action == "BUY": ...              # 第 2 步
    else:                     pass             # HOLD 什么都不做
```

### 3.2 `reason` 取值

| reason | 触发条件 |
|---|---|
| `top10_rank_buy` | 综合排名 ≤10 且当前未持有 |
| `hold_within_buffer` | 已持有且综合排名 ≤30 |
| `hold_not_evaluable` | 已持有但当日算不出排名（停牌/数据缺失）→ 保留，**不假设卖出** |
| `exit_rank_over_30` | 已持有且综合排名 >30 |
| `exit_removed_from_index` | 已持有但当日已不在沪深300 |

### 3.3 `target_weight` 与 `trade_weight`（本模块最容易被误解的地方）

| 字段 | 谁用 | 含义 |
|---|---|---|
| `target_weight` | D / E 分析 | 股票在**目标组合**中的等权权重 = 1/N。BUY 与 HOLD 都有值，同一调仓日之和为 1 |
| `trade_weight` | **C 执行** | 本次**需要交易到**的权重：`BUY` → 1/N；`HOLD` → **NaN（不交易）**；`SELL` → 0 |

**为什么 HOLD 的 `trade_weight` 是 NaN 而不是 1/N：**

本策略采用"**仅在新开仓时分配资金**"，不是定期等权再平衡：

- 新买入 → 按 `1/N × 当前总权益` 买入；
- 已持有 → **完全不交易**，权重随价格自然漂移。

因此 `HOLD` 必须是"不交易"。若 C 把 HOLD 当成"再平衡到 1/N"，
结果就与研究阶段的回测口径不一致了。

**C 只需要看 `trade_weight` 决定动不动手**：
`NaN` 一律跳过，`0` 表示卖光，`>0` 表示按该比例买入。

### 3.4 输出行覆盖范围

只输出 **当前持仓 ∪ 目标持仓** 的并集，不是全市场 300 行/日。
需要全市场因子面板请用 `prepare_factors()`（§4.4）。

---

## 4. 公开 API

```python
from strategy import (
    # 常量
    ACTION_BUY, ACTION_HOLD, ACTION_SELL, ACTION_PRIORITY, SIGNAL_COLUMNS, OFFICIAL_PARAMS,
    # 配置与数据
    StrategyConfig, MarketData,
    # 校验与工具
    validate_input_data, build_membership_from_snapshots,
    # 因子
    calculate_relative_momentum, calculate_short_term_reversal,
    filter_eligible_universe, calculate_cross_sectional_ranks,
    calculate_composite_score, prepare_factors,
    # 选股与信号
    get_rebalance_dates, select_target_stocks, generate_target_weights,
    generate_signals,
    # 可选实验模块
    MarketBreadthOverlay,
)
```

### 4.1 主入口 `generate_signals`

```python
generate_signals(
    market: MarketData,
    config: StrategyConfig | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    initial_holdings: Iterable[str] | None = None,
    holdings_by_date: Mapping[pd.Timestamp, Iterable[str]] | None = None,
    factors: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame
```

| 参数 | 说明 |
|---|---|
| `config` | 默认即**正式配置**；若传入非正式配置，会发出 `RuntimeWarning` |
| `start` / `end` | 信号区间（含端点）。**只截取调仓日，不改变调仓锚点**（§5）；`start > end` 直接报错 |
| `initial_holdings` | 首个调仓日之前的持仓 |
| `holdings_by_date` | 实际持仓模式，见 §4.3 |
| `factors` | 可选，复用 `prepare_factors()` 的结果，避免分段回测重复计算 |

### 4.2 正式参数与实验参数（v2.1.0 新增）

正式策略参数固定写在模块常量 `OFFICIAL_PARAMS` 中：0.8/0.2、前10买/前30持、最多10只、20交易日调仓、250/20/20 窗口。

```python
cfg = StrategyConfig()                    # 正式配置（推荐）
cfg = StrategyConfig.official()           # 同上，语义更明确
cfg.is_official                           # True
cfg.deviations_from_official              # {} —— 空字典表示完全等于正式参数
```

任何核心参数偏离正式值都会**在构造时报错**：

```python
StrategyConfig(score_weight_momentum=0.9, score_weight_reversal=0.1)
# ValueError: 参数偏离正式策略配置，拒绝构造 ...

StrategyConfig.experimental(score_weight_momentum=0.9, score_weight_reversal=0.1)
# 允许构造，但 is_official == False，且 generate_signals 会发 RuntimeWarning
```

**E 成员建议**：在 `main.py` 里打印 `cfg.is_official`，并在报告里注明本次回测用的是正式还是实验参数。

### 4.3 两种运行模式

| 模式 | 触发方式 | 用途 | 持仓来源 |
|---|---|---|---|
| **信号模式** | `holdings_by_date=None`（默认） | 一次性生成全部信号，再交给 C 模拟成交 | 策略内部按"假设全部成交"推进 |
| **实际持仓模式** | `holdings_by_date={...}`（**传 dict 即启用，空 dict 也算启用**） | C 逐日推进并把成交结果反馈给策略 | **完全以外部传入的持仓为准** |

**关键约束（v2.1.0 修复）**：

- 判断条件是 `holdings_by_date is not None`，**不是**真假判断。
  所以传入空字典 `{}` 不会被静默当成"信号模式"，而是因覆盖度不足**直接报错**；
- 实际持仓模式必须为**每一个调仓日**提供记录，缺一个就报错。
  确实没有持仓的调仓日请写成 `{该日期: set()}`；
- 传入的日期若不在本次调仓日集合内，会发 `RuntimeWarning`（记录不生效）。

### 4.4 因子面板

```python
factors = prepare_factors(market, config)
# keys: rs250_skip20, rev20, rank_momentum, rank_reversal, score, eligible, rank
```

### 4.5 市场广度实验模块（默认不启用）

```python
overlay = MarketBreadthOverlay()            # 100/70/50 映射
breadth = overlay.compute_breadth(market)   # 每日广度 Series
scaled  = overlay.apply(target_weights, breadth_value)
```

- 主策略 `generate_signals` **不包含**广度仓位控制；
- 若把 `StrategyConfig(enable_breadth_overlay=True)` 传给它，会**抛 `NotImplementedError`**，
  而不是静默什么都不做；
- 广度定义：当日沪深300成分股中「收盘价 > MA20」的比例；
  **分母只统计 MA20 有效且有收盘价的股票**（停牌、上市不足 20 天不计入）。

---

## 5. 调仓日期规则

```
第 1 步：在【全部日历】上找第一个"有效股票池非空"的日期 → 这是锚点
第 2 步：从锚点起，每隔 20 个交易日取一个调仓日
第 3 步：start / end 只用于【截取】这个序列，不参与锚点计算
```

**为什么必须固定锚点**：若先按 `start` 截断再找锚点，
"全样本回测"和"单年回测"会得到两套调仓日，分段结果无法与整体对应，
样本外测试也失去意义。

`get_rebalance_dates()` 会校验 `eligible.index` 与 `calendar` 完全一致，
不一致直接报错（避免按位置对齐时静默算错）。

---

## 6. 与 C（backtest.py）对接的完整流程

```
1. 取出 signal_date = T 的全部信号（已按 SELL→BUY→HOLD 排好）
2. SELL：在 T+1 开盘尝试卖出全部股数
     - 停牌 / 跌停 → 卖不掉 → 【保留持仓】，下一个调仓日再试
3. BUY ：在 T+1 开盘尝试买入
     金额 = trade_weight × (T 日收盘总权益)
     - 涨停 / 停牌 / 现金不足 → 跳过，这笔钱留作现金
     - 不足 100 股 → 向下取整
4. HOLD：不做任何操作
5. 用 T+1 收盘价更新市值
6. 把实际持仓记下来，下个调仓日通过 holdings_by_date 回传给策略
```

**四条硬约束**：
1. 信号 `signal_date = T`，只能用 T 及之前的数据；不得把 T+1 开盘价回传给策略；
2. 买入金额以 `trade_weight` 为准，**不要写死 10%**；
3. 卖出失败必须保留实际持仓，并在下一调仓日回传；
4. `trade_weight` 之和 ≤ 1，未成交部分自然成为现金。

---

## 7. 异常与告警一览

| 情况 | 策略行为 |
|---|---|
| `membership` 含 NaN / 非 0-1 值 | **ValueError** |
| `close` 含 0、负数、inf | **ValueError** |
| `close.columns` 重复 | **ValueError** |
| 日历带时区 / 非升序 / 有重复 | **ValueError** |
| 总行数 < 251 | **ValueError** |
| 持仓含未知股票 | **ValueError**（可设 `on_unknown_holdings="drop"` 改为剔除+告警） |
| `holdings_by_date` 覆盖不全（含空字典） | **ValueError** |
| `holdings_by_date` 含非调仓日 | **RuntimeWarning** |
| `start > end` | **ValueError** |
| `eligible.index` 与 `calendar` 不一致 | **ValueError** |
| 传入非正式配置 | **RuntimeWarning** |
| 某日成分股全为空 / 预热期 | **RuntimeWarning** |
| 区间内无可调仓日 | **RuntimeWarning**，返回空表 |
| `enable_breadth_overlay=True` | **NotImplementedError** |

---

## 8. StrategyConfig 参数表

`frozen=True`，构造后不可修改；核心参数必须等于 `OFFICIAL_PARAMS`。

| 参数 | 默认值 | 来源 | 属于核心参数 |
|---|---|---|---|
| `score_weight_momentum` | **0.8** | 研究报告 | ✅ |
| `score_weight_reversal` | **0.2** | 研究报告 | ✅ |
| `top_n_buy` | **10** | 任务定义 | ✅ |
| `top_n_hold` | **30** | 任务定义（缓冲） | ✅ |
| `max_positions` | **10** | 任务定义 | ✅ |
| `rebalance_days` | **20** | 任务定义（交易日） | ✅ |
| `momentum_lookback` | **250** | 12-1 定义 | ✅ |
| `momentum_skip` | **20** | 12-1 定义 | ✅ |
| `reversal_window` | **20** | 任务定义 | ✅ |
| `min_history` | **251** | = lookback + 1 | ❌（派生量） |
| `weight_mode` | `"equal_full"` | 与研究回测一致（1/N） | ❌ |
| `on_unknown_holdings` | `"error"` | 未知持仓默认报错 | ❌ |
| `enable_breadth_overlay` | **False** | 主策略不启用 | ❌ |
| `allow_experimental` | **False** | 偏离核心参数的必要开关 | — |

---

## 9. 版本变更

### v2.1.0（第二轮审查）

| 变更 | 类型 | 对 C 的影响 |
|---|---|---|
| **信号排序改为 SELL→BUY→HOLD** | 行为修正 | C 可以按行顺序直接执行 |
| **`holdings_by_date={}` 现在会报错** | 行为修正 | 传 dict 即启用实际持仓模式，必须逐日给全 |
| **核心参数偏离时构造报错** | 行为修正 | 实验必须用 `StrategyConfig.experimental(...)` |
| 新增 `factors` 参数 | 接口新增 | 分段回测可复用因子面板 |
| 新增 `ACTION_PRIORITY`、`OFFICIAL_PARAMS`、`is_official` | 接口新增 | E 可打印本次是否正式配置 |
| `build_membership_from_snapshots` 新增 `columns` 参数 | 接口新增 | B 可直接对齐到 `close.columns` |
| `start > end`、`eligible` 索引不一致改为报错 | 行为修正 | 参数错误会立即暴露 |
| 信号内容 | **未变** | 1173 条信号、持仓、权重与研究阶段完全一致 |

### v2.0.0（第一轮工程优化）

新增 `trade_weight`；HOLD 明确为不交易；调仓锚点全局固定；
`membership` NaN 报错；`min_history` 250→251；未知持仓默认报错。

---

## 10. 需要其他成员确认的事项

1. **B**：`close` 是否已是后复权宽表？若是长表请在数据层 pivot。
2. **B**：`membership` 是否已按 as-of 展开？若只有快照，请用 `build_membership_from_snapshots(..., columns=close.columns)`。
3. **C**：是否接受"按信号表行顺序执行"（SELL→BUY→HOLD）？
4. **C**：买入金额是否以 `trade_weight` 为准（而不是写死 10%）？
5. **C**：卖出失败（跌停/停牌）时，能否保留实际持仓并在下一调仓日通过 `holdings_by_date` 回传？
6. **D/E**：是否需要全市场因子面板？用 `prepare_factors()` 获取，不要走信号表。
7. **E**：`main.py` 是否会在报告里标注 `config.is_official`？
