# 策略模块修改报告（第二轮审查）

> 模块：`strategy.py` ｜ 版本：v2.0.0 → **v2.1.0**
> 时间：2026-11-23 ｜ 负责人：A 成员
> 性质：**工程审查与修复，不是重新研究策略。因子公式、80/20 权重、10/30 缓冲、
> 20 交易日调仓、等权新开仓语义全部未改。**
>
> 上一轮的修改记录已备份为：`backup/STRATEGY_MODIFICATION_REPORT_round1_20261123.md`

---

## 0. 本轮结论摘要

| 项目 | 结果 |
|---|---|
| 确认并修复的 P0 问题 | **3 项**（空字典静默降级、信号排序与契约相反、正式参数无约束） |
| 修复的 P1 问题 | **6 项** |
| 处理的 P2 建议 | **3 项** |
| 未修改的策略参数 | 全部（0.8/0.2、10/30/10、20 日、250/20/20） |
| 单元测试 | **56 项全部通过**（本轮新建） |
| 改动前后信号对比（真实数据） | **1173 行 × 12 列内容完全一致**，仅行顺序改变 |
| 策略决策是否改变 | **未改变** |

---

## 1. 审查方法：先区分三类信息

任务特别提醒：修改报告里的"52 项测试通过""真实数据回归一致"只是**上一轮的声明**，
不能直接当作已证事实。所以我分三层处理：

| 层次 | 内容 | 本轮处理 |
|---|---|---|
| **源码事实** | `strategy.py` 1388 行，逐函数阅读 13 个公开接口 | 直接引用行号 |
| **文档声明** | 上一轮声称"52 项测试通过""真实数据回归一致" | **独立复跑验证** |
| **本轮实测** | 我新建的 56 项测试、真实数据回归、改动前后对比 | 见 `strategy_test_results.md` |

**独立复跑结果**：上一轮那 52 项测试**确实全部通过**（3.12 秒）；
真实数据回归也**确实复现**（80 个调仓日、首日 2019-06-13、与研究引擎重合率中位数 100%）。
**上一轮这两条声明成立。**

---

## 2. 审查发现的问题清单

### P0（必须修复，共 3 项，全部已修复）

| 编号 | 问题 | 代码位置（v2.0.0） | 状态 |
|---|---|---|---|
| P0-1 | 空字典持仓被静默降级为"信号模式" | L1212 `if holdings_by_date:` | ✅ 已修复 |
| P0-2 | 信号排序把 SELL 排到最后，与接口契约相反 | L1291–1294 | ✅ 已修复 |
| P0-3 | 正式策略参数完全没有约束（0.9/0.1 可静默通过） | L179–186 | ✅ 已修复 |

### P0-4 / P0-5：经审查确认**已正确**，无需修改

任务点名的另外两项 P0，我逐条核过，**当前实现是对的**：

**P0-4 历史成分股处理** ✅
- `membership` 含 NaN → `_as_bool_membership()` 先检查再转换，抛 `ValueError`（v2.0.0 已修）；
- 非 0/1 取值、字符串 → 报错；
- `build_membership_from_snapshots()` 用 `DatetimeIndex.get_indexer(method="pad")` 做 as-of 展开，
  即"t 日成分股 = 日期 ≤ t 的最近快照"，不会用未来快照补历史；
- 快照日期与交易日历通过 `calendar` 参数对齐；
- 调入/调出通过"每日布尔矩阵"表达，持仓股不在矩阵内即触发 `exit_removed_from_index`；
- 代码类型：内部统一字符串键做匹配，输出保留 `close.columns` 原始类型。

**P0-5 权重与持仓逻辑** ✅
- `target_weight` = 目标组合等权权重（展示用）；
- `trade_weight`：BUY = 1/N，**HOLD = NaN**，SELL = 0；
- HOLD 不交易、不做再平衡；
- 实际持仓由 C 通过 `holdings_by_date` 反馈；
- 未成交订单不会被策略假设为已成交（策略内部在信号模式下只是"推进名义持仓"，
  实际持仓模式完全以外部反馈为准）。

### P1（建议修复，共 7 项，已修 6 项）

| 编号 | 问题 | 位置 | 本轮处理 |
|---|---|---|---|
| P1-1 | 快照展开的列与 `close.columns` 不保证对齐 | `build_membership_from_snapshots` | ✅ 新增 `columns` 参数 |
| P1-2 | 最终排序直接用原始 `symbol`（int/str 混合时顺序不确定） | L1293 | ✅ 改用字符串临时键 |
| P1-3 | `holdings_by_date` 的多余日期被静默忽略 | L1213 | ✅ 改为 `RuntimeWarning` |
| P1-4 | `generate_signals` 每次都重算全部因子 | L1401 | ✅ 新增 `factors` 参数 |
| P1-5 | `start > end` 静默返回空表 | L1203 | ✅ 改为报错 |
| P1-6 | `get_rebalance_dates` 按位置对齐 `eligible`，不校验索引 | 函数入口 | ✅ 新增索引校验 |
| P1-7 | `momentum.replace()` 对全表做两次拷贝 | `filter_eligible_universe` | ✅ 改用数组 `np.isfinite` |

### P2（优化建议，处理 3 项）

| 编号 | 内容 | 处理 |
|---|---|---|
| P2-1 | `__all__` 未导出 `ACTION_*` 常量 | ✅ 已导出，另加 `ACTION_PRIORITY`、`OFFICIAL_PARAMS` |
| P2-2 | 模块 docstring 的用法示例被 grep 误认为真实 import | ✅ 改为 `>>>` 交互式风格 |
| P2-3 | `_compute_rank_matrix` 逐日构造 DataFrame | ⏸ 保留现状：1843 天约 1.8 秒，可接受；改动风险大于收益 |
| P2-4 | `validate_input_data` 被调用两次 | ⏸ 保留：重复校验无副作用，加缓存标记反而增加复杂度 |
| P2-5 | `_lookup` 逐格 `.at` 取值 | ⏸ 保留：1173×6 次调用，实测耗时可忽略 |

---

## 3. P0 问题的详细修复说明

### P0-1　空字典持仓被静默降级

**问题代码（v2.0.0 L1212）**

```python
if holdings_by_date:          # ← 空字典 {} 是 falsy，整段被跳过
    ...
```

**原因**：Python 中 `{}` 为假。C 传空字典时，实际持仓模式被静默跳过，
策略退回"假设所有委托都成交"的信号模式。

**实测证据（修复前）**：
```
传入 {} -> 未报错，返回 50 行（被当成"信号模式"，静默跳过实际持仓校验）
```

**影响**：回测会系统性高估成交达成率，且**没有任何提示**。
这正是任务强调的"不允许缺少反馈时假设委托成功"。

**修复（v2.1.0）**

```python
if holdings_by_date is not None:      # ← 只要传了 dict 就进入实际持仓模式
    ...
    missing = [d for d in rebalance_dates if d not in override_holdings]
    if missing:
        raise ValueError(
            "启用实际持仓模式（holdings_by_date）时，必须为每一个调仓日提供实际持仓，"
            f"但本次传入 {len(override_holdings)} 条记录，"
            f"有 {len(missing)} 个调仓日缺失，首个缺失的是 {missing[0].date()}。"
            ...
            "（提示：若某个调仓日确实没有任何持仓，请写成 {该日期: set()}）"
        )
```

**修复后实测**：
```
传入 {} -> ValueError: 启用实际持仓模式（holdings_by_date）时，必须为每一个调仓日提供实际持仓，但本次传入 0 条记录，有 5 个调仓日缺失...
```

**语义澄清**：
| 传入值 | 含义 |
|---|---|
| 不传 / `None` | 信号模式（正常的两段式用法） |
| `{}` | 声明启用实际持仓模式，但一条记录都没给 → **报错** |
| `{日期: set()}` | 该调仓日确实空仓 → 正常 |

---

### P0-2　信号排序与接口契约相反

**问题代码（v2.0.0 L1291–1294）**

```python
# 排序：按日期 → 动作（BUY 在前，方便回测先卖后买的处理）→ 名次 → 代码
signals = signals.sort_values(
    ["signal_date", "action", "rank", "symbol"], kind="mergesort"
)
```

**原因**：按 `action` **字符串**排序，字典序为 `"BUY" < "HOLD" < "SELL"`，
SELL 被排到最后。而接口文档 §6 明确要求"先处理 SELL，再处理 BUY"。
另外那行注释本身也自相矛盾（"BUY 在前，方便先卖后买"）。

**真实数据证据（修复前，80 个调仓日）**：
```
2019-07-11: ['BUY', 'HOLD', 'SELL']
2019-08-08: ['BUY', 'HOLD', 'SELL']
每个调仓日首条信号: {'BUY': 78, 'HOLD': 2}
```

**影响**：C 若按行顺序执行，会**先买后卖**；资金不足时买入被跳过，
回测口径与"先卖后买"不一致。

**修复（v2.1.0）**

```python
# 模块级常量
ACTION_PRIORITY = {
    ACTION_SELL: 0,          # 第一步：卖出，释放现金
    ACTION_BUY: 1,           # 第二步：买入，使用现金
    ACTION_HOLD: 2,          # 第三步：不交易
    ACTION_NO_ACTION: 3,
}

# 排序时
signals["_action_priority"] = signals["action"].map(ACTION_PRIORITY)
signals["_symbol_key"] = signals["symbol"].map(str)      # 混合类型代码也能稳定排序
signals = signals.sort_values(
    ["signal_date", "_action_priority", "rank", "_symbol_key"], kind="mergesort"
).reset_index(drop=True)
signals = signals[SIGNAL_COLUMNS]                        # 删掉临时列，列结构与契约一致
```

**修复后实测（同一份真实数据）**：
```
2019-07-11: ['SELL', 'BUY', 'HOLD']
2019-08-08: ['SELL', 'BUY', 'HOLD']
2019-09-05: ['SELL', 'BUY', 'HOLD']
```
且**1173 行信号内容与修复前完全一致**——说明只改了行顺序，没有改任何选股决策。

---

### P0-3　正式策略参数没有任何约束

**问题代码（v2.0.0 L179–186）**

```python
total_weight = self.score_weight_momentum + self.score_weight_reversal
if not np.isclose(total_weight, 1.0, atol=1e-9):
    raise ValueError(...)
```

**原因**：`frozen=True` 只防"实例化后修改"，**不防"实例化时传别的值"**。
只要两个权重加起来等于 1，任何组合都能构造成功。

**实测证据（修复前）**：
```
(0.8, 0.2)  -> 允许通过, is_official 属性存在? False
(0.9, 0.1)  -> 允许通过, is_official 属性存在? False
(0.7, 0.3)  -> 允许通过, is_official 属性存在? False
```

**影响**：任何人只要在 `main.py` 里改一个参数，就能跑出历史收益更好的结果
（研究阶段已证明 0.9/0.1 的年化 18.77% 高于 0.8/0.2 的 13.61%，但它是**噪声尖峰**：
0.95 又掉回 12.88%、1.00 只有 11.72%），而报告里完全看不出用的是不是正式策略。

**修复（v2.1.0）**

```python
# 模块级：正式策略的固定参数
OFFICIAL_PARAMS = {
    "score_weight_momentum": 0.8, "score_weight_reversal": 0.2,
    "top_n_buy": 10, "top_n_hold": 30, "max_positions": 10,
    "rebalance_days": 20, "momentum_lookback": 250,
    "momentum_skip": 20, "reversal_window": 20,
}

# StrategyConfig 内
allow_experimental: bool = False         # 新增字段

# __post_init__ 中
deviations = {name: (official, getattr(self, name))
              for name, official in OFFICIAL_PARAMS.items()
              if getattr(self, name) != official}
if deviations and not self.allow_experimental:
    raise ValueError("参数偏离正式策略配置，拒绝构造：\n  " + detail + ...)

# 辅助接口
cfg.is_official                    # 是否完全等于正式参数
cfg.deviations_from_official       # {参数名: (正式值, 当前值)}
StrategyConfig.official()          # 正式配置工厂
StrategyConfig.experimental(**kw)  # 实验配置工厂（自动 allow_experimental=True）
```

**修复后实测**：
```
(0.9,0.1) 构造     -> ValueError: 参数偏离正式策略配置，拒绝构造
(0.9,0.1) 用 experimental -> 允许，is_official=False
generate_signals 用实验配置 -> RuntimeWarning: 当前使用的不是正式策略参数...
```

**为什么选"报错"而不是"只警告"**：警告很容易被忽略，而"用实验参数跑正式回测"
是本项目最需要防范的学术风险。用报错 + 显式工厂方法，既拦住误用，又保留了实验能力。

---

## 4. 未改变的策略内容（逐项核对）

| 项目 | 固定值 | 本轮是否改动 |
|---|---|---|
| 股票池 | 沪深300历史时点成分股 | ❌ 未改 |
| 长期动量 | 250 日，剔除最近 20 日 | ❌ 未改 |
| 短期反转 | 20 日 | ❌ 未改 |
| 评分权重 | 0.8 / 0.2 | ❌ 未改（且新增了强制约束） |
| 买入排名 | 前 10 | ❌ 未改 |
| 持有排名 | 前 30 | ❌ 未改 |
| 最大持仓 | 10 只 | ❌ 未改 |
| 调仓周期 | 20 个市场交易日 | ❌ 未改 |
| 持仓权重 | 等权 1/N，仅新开仓分配 | ❌ 未改 |
| 市场广度 | 独立实验模块，默认关闭 | ❌ 未改 |
| ATR / MA20 / POS20 / MACD / RSI | 一律不使用 | ❌ 未新增 |

**没有为了提高收益改动任何参数，也没有新增任何指标或止损规则。**

---

## 5. 改动前后差异（真实数据实测）

脚本：`compare_versions.py`（把 v2.0.0 备份当作独立模块加载，与 v2.1.0 逐列对比）

| 对比项 | v2.0.0 | v2.1.0 | 结论 |
|---|---|---|---|
| 信号行数 | 1173 | 1173 | 一致 |
| 输出列数 | 12 | 12 | 一致 |
| **按 (日期,代码) 对齐后逐列内容** | — | — | **完全一致** |
| 每个调仓日动作顺序 | `BUY → HOLD → SELL` | **`SELL → BUY → HOLD`** | 按契约修正 |
| HOLD 的 `trade_weight` | 全 NaN | 全 NaN | 一致 |
| BUY 的 `trade_weight` | = 目标权重 | = 目标权重 | 一致 |
| SELL 的 `trade_weight` | 全 0 | 全 0 | 一致 |
| 平均持仓数 | 10.00 | 10.00 | 一致 |
| 每期权重和 | 1.0000 | 1.0000 | 一致 |
| 与研究引擎选股重合率 | 98.2%（中位 100%） | 98.2%（中位 100%） | 一致 |

**结论：本轮修改没有改变任何策略决策，只修正了输出顺序和防护性校验。**

---

## 6. 接口变更清单

| 变更 | 类型 | 影响方 | 说明 |
|---|---|---|---|
| 信号按 `SELL→BUY→HOLD` 排序 | 行为修正 | C | 可按行顺序直接执行 |
| `holdings_by_date={}` 现在报错 | 行为修正 | C | 传 dict 即启用，必须逐日给全 |
| 核心参数偏离时报错 | 行为修正 | E/所有人 | 实验须用 `StrategyConfig.experimental(...)` |
| 新增 `factors` 参数 | 接口新增 | C/E | 分段回测可复用因子面板 |
| 新增 `ACTION_PRIORITY` / `OFFICIAL_PARAMS` | 接口新增 | C/E | 可直接 import 使用 |
| 新增 `is_official` / `deviations_from_official` / `official()` / `experimental()` | 接口新增 | E | 便于报告标注 |
| `build_membership_from_snapshots(..., columns=)` | 接口新增 | B | 对齐到 `close.columns` |
| `start > end` 报错 | 行为修正 | E | 参数错误立即暴露 |
| `get_rebalance_dates` 校验 `eligible.index` | 行为修正 | 内部/高级用法 | 防止按位置算错 |
| 非正式配置发 `RuntimeWarning` | 接口新增 | E | 提醒结果不能作正式结论 |

---

## 7. 数学与金融逻辑复核

### 7.1 扣除指数收益到底起什么作用（不能夸大）

同一交易日内，沪深300收益对**所有股票是同一个常数 c**。
给向量 `(x₁,…,xₙ)` 同时减去 c，大小关系保持不变：

```
xᵢ > xⱼ  ⟺  xᵢ − c > xⱼ − c
```

因此**横截面排名、Top10 选取、最终持仓完全不受影响**。

扣除指数有两个作用：
1. 让因子值变成"超额收益"，可直接读作"比大盘多涨了多少"，便于解释和跨期比较；
2. 指数大幅波动时数值尺度更稳定。

**它不提供任何额外的选股能力。**

**真正提供信息的是两个不同的时间窗口**：250 日长窗口捕捉趋势延续，
20 日短窗口捕捉均值回复。同一个价格序列在不同尺度上方向相反，这才是策略的信息来源。

> 必须避免的说法：
> ❌"扣除指数收益让动量因子更纯粹，提高了 alpha"
> ✅"扣除指数收益只赋予超额收益的经济含义，不改变排名结果"

### 7.2 反转因子为什么"也必须"扣指数（目的不同）

`REV20` 若不减指数收益，在熊市里会把"整个市场都在跌"误判为"个股超跌"，
从而选出一堆只是跟随大盘下跌的股票。**这是纠正偏差，不是增强信号。**

### 7.3 IC 的正确解释

- IC 为正只说明"因子值与未来收益在截面上正相关"，**不等于策略一定赚钱**；
  策略还受换手成本、集中度、右尾依赖影响。
- 历史 IC 与历史回测**不构成未来收益保证**。
- 研究阶段的 block bootstrap 置信区间为 `[−0.13, 1.36]`，与基准区间大幅重叠，
  即**统计上不显著**。

---

## 8. 本轮未能验证的部分（如实说明）

| 项目 | 状态 | 原因 |
|---|---|---|
| 与其他成员模块的集成 | **未验证** | B/C/D/E 的代码未提供 |
| 真实历史成分股的准确性 | **部分验证** | 本工作区存在上一轮数据，我做了回归与快照重建比对；但这批数据不是本次任务提供的，换环境不可复现 |
| 涨跌停、停牌成交约束 | **未验证** | 属 C 的职责，本模块只输出意图 |
| 全 A 股规模性能 | **未验证** | 当前 509 只 × 1843 天约 1.8 秒，5000 只未实测 |
| 并发调用安全 | **未验证** | 模块无全局可变状态，理论上安全 |

---

## 9. 需要你确认的事项

1. **P0-3 的严格程度**：目前是"偏离即报错"。若你觉得课程演示时想临时对比参数太麻烦，
   可以改成"只警告"，但我建议保持报错——它防的正是最需要防的事。
2. **C 是否接受按行顺序执行**（SELL→BUY→HOLD），还是希望额外加一个 `exec_priority` 列？
3. **B 是否会用 `build_membership_from_snapshots(..., columns=close.columns)`**，
   还是希望我在函数内部自动从 `close` 取列（那需要改函数签名，把 close 传进来）。

---

## 10. 交付文件

| 文件 | 说明 |
|---|---|
| `strategy.py` | v2.1.0，本轮修改后的正式版本 |
| `STRATEGY_INTERFACE.md` | 接口契约 v2.1.0（已同步全部变更） |
| `tests/test_strategy.py` | 56 项单元测试（本轮新建） |
| `strategy_test_results.md` | 实际测试结果报告 |
| `STRATEGY_MODIFICATION_REPORT.md` | 本文件 |
| `compare_versions.py` | 改动前后对账脚本 |
| `backup/` | v2.0.0 原始代码与文档备份 |
| `verify_real_data.py` / `verify_p0_fixes.py` | 真实数据回归与 P0 专项验证 |
