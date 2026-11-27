# 测试执行报告（strategy_test_results）

> 模块：`strategy.py` **v2.1.0** ｜ 测试文件：`tests/test_strategy.py`（本轮新建）
> 执行时间：2026-11-23
> 执行命令：`cd quant_system && python -m pytest tests/test_strategy.py -v`
> **最终结果：56 项全部通过（56 passed in 3.87s）**

---

## 1. 测试环境

| 项 | 值 |
|---|---|
| Python | 3.13.5 |
| pandas | 2.2.3 |
| numpy | 2.1.3 |
| pytest | 8.3.4 |
| 平台 | Windows (win32) |
| 网络依赖 | 无 |
| 测试数据 | 全部人工构造（正弦轮动 / 单调趋势），可用纸笔验算 |

---

## 2. 任务要求的 23 项测试：逐项对照

| 要求 | 内容 | 对应测试函数 | 结果 |
|---|---|---|---|
| 1 | 12-1 动量公式 | `test_01_relative_momentum_formula`、`test_01b_*` | ✅ |
| 2 | REV20 计算公式 | `test_02_short_term_reversal_formula` | ✅ |
| 3 | 动量排名方向 | `test_03_momentum_rank_direction`、`test_04b_*` | ✅ |
| 4 | 反转排名方向 | `test_04_reversal_rank_direction`、`test_04b_*` | ✅ |
| 5 | 80/20 综合评分 | `test_05_composite_score_80_20`、`test_05b_*` | ✅ |
| 6 | 前 10 买入 | `test_06_top10_buy_rule` | ✅ |
| 7 | 11–30 名持仓缓冲 | `test_07_hold_when_rank_between_11_and_30`、`test_07b_*` | ✅ |
| 8 | 跌出前 30 名卖出 | `test_08_exit_when_rank_over_30` | ✅ |
| 9 | 最大持仓不超过 10 只 | `test_09_max_positions_never_exceeded` | ✅ |
| 10 | 等权权重计算 | `test_10_equal_weight_calculation` 等 4 项 | ✅ |
| 11 | BUY/HOLD/SELL 的 trade_weight | `test_11_trade_weight_semantics` | ✅ |
| 12 | membership 缺失值报错 | `test_12_membership_nan_raises` 等 4 项 | ✅ |
| 13 | 整数股票代码 | `test_13_integer_symbols` | ✅ |
| 14 | 字符串股票代码 | `test_14_string_symbols_with_suffix` | ✅ |
| 15 | 历史数据不足 | `test_15_insufficient_history_raises` 等 3 项 | ✅ |
| 16 | 调仓锚点一致性 | `test_16_rebalance_anchor_stable_across_windows` 等 3 项 | ✅ |
| 17 | 实际持仓模式 | `test_17_actual_holdings_mode`、`test_17b_*` | ✅ |
| 18 | 空字典持仓输入 | `test_18_empty_dict_triggers_error`、`test_18b_*` | ✅ |
| 19 | 未知持仓 | `test_19_unknown_holding_raises`、`test_19b_*` | ✅ |
| 20 | 停牌股票处理 | `test_20_suspended_not_sold` 等 3 项 | ✅ |
| 21 | 并列排名稳定性 | `test_21_ties_deterministic`、`test_21b_*` | ✅ |
| 22 | 未来函数检查 | `test_22_no_lookahead_by_truncation`、`test_22b_*` | ✅ |
| 23 | 市场广度计算 | `test_23_breadth_denominator_excludes_invalid_ma` 等 3 项 | ✅ |

**23/23 全部覆盖且通过。**

---

## 3. 本轮 P0/P1 修复的专项测试

| 修复项 | 测试函数 | 验证内容 | 结果 |
|---|---|---|---|
| P0-1 空字典 | `test_18_empty_dict_triggers_error` | `{}` 触发覆盖度报错，不再静默降级 | ✅ |
| P0-1 补充 | `test_18b_none_means_simulation_mode` | `None` 才是信号模式 | ✅ |
| P0-2 排序 | `test_p0_2_signal_order_sell_first` | 同一天既卖又买时 SELL 必须在前 | ✅ |
| P0-3 参数约束 | `test_p0_3_official_params_enforced` | 0.9/0.1 与 top_n_buy=8 均被拒；experimental 可用 | ✅ |
| P0-3 补充 | `test_p0_3b_experimental_run_warns` | 实验配置跑信号发 RuntimeWarning | ✅ |
| P1-1 快照列对齐 | `test_12d_snapshot_columns_alignment` | 输出列 == 目标列，缺失股票填 False | ✅ |
| P1-1 补充 | `test_12e_snapshot_code_format_mismatch_raises` | 代码格式完全不匹配时报错 | ✅ |
| P1-4 因子复用 | `test_p1_factors_can_be_reused` | 传入 factors 与内部重算结果一致 | ✅ |
| P1-4 补充 | `test_p1_factors_missing_keys_raises` | 残缺因子面板报错 | ✅ |
| P1-3 多余日期 | `test_p1_holdings_extra_dates_warn` | 非调仓日记录触发 RuntimeWarning | ✅ |
| P1-5 区间方向 | `test_p1_start_after_end_raises` | `start > end` 报错 | ✅ |
| P1-6 索引校验 | `test_16c_rebalance_dates_reject_misaligned_index` | `eligible` 索引不一致报错 | ✅ |

---

## 4. 开发过程中出现的失败与修复（如实记录）

本轮测试首次运行是 **55 passed / 1 failed**，修复后 56 项全通过。

### 失败：`test_p0_2_signal_order_sell_first`

```
AssertionError: 测试数据没有产生「同一天多种动作」的场景
assert 0 > 0
```

**原因**：我构造的 `rotating` 行情只有 **15 只股票**，而 `top_n_hold = 30`。
任何持仓的排名都 ≤ 30，永远不会因排名跌出而卖出，因此没有"同一天既卖又买"的场景。

**这不是代码缺陷，而是测试数据设计问题**——但它恰好反过来证明了缓冲机制在工作：
股票池小于持有门槛时，策略根本不会因为排名而卖出。

**修复**：把该测试与 `test_11` 的股票池改为 **40 只**（> top_n_hold），
并在测试 docstring 中写明这个前提。

**修复后**：通过，且新增断言 `days_with_sell_and_buy > 0`，确保关键场景一定被覆盖。

### 另外两处语法/环境问题

1. f-string 内嵌双引号导致 `SyntaxError` → 改用「」；
2. `compare_versions.py` 加载备份模块时 dataclass 报
   `'NoneType' object has no attribute '__dict__'`
   → 因为模块未注册进 `sys.modules`，加 `sys.modules[name] = module` 后解决。

---

## 5. 独立复跑上一轮的声明（不采信文档）

任务要求区分"文档声明"和"实际验证"。我对上一轮的两条关键声明做了独立复跑：

| 上一轮声明 | 我的复跑结果 | 是否成立 |
|---|---|---|
| "52 项测试全部通过" | `52 passed in 3.12s` | ✅ 成立 |
| "真实数据回归完全一致" | 80 个调仓日、首日 2019-06-13、383/417/373 条信号、与研究引擎重合率中位数 100% | ✅ 成立 |

**说明**：真实数据来自本工作区（`feasibility_audit/audit_data/`，1843 日 × 509 只，23 MB）。
这批数据**不是本次任务提供的**，若在其他环境运行，上述回归结论不可复现。
若没有这批数据，我只能做合成数据测试，不能做真实行情验证。

---

## 6. 改动前后对账（真实数据）

脚本：`compare_versions.py`。把 v2.0.0 备份当作独立模块加载，与 v2.1.0 逐列对比：

| 检查项 | 结果 |
|---|---|
| 旧版信号行数 / 新版 | 1173 / 1173 |
| **按 (日期, 代码) 对齐后逐列内容** | **完全一致** |
| 动作出现顺序（旧） | `BUY → HOLD → SELL` |
| 动作出现顺序（新） | **`SELL → BUY → HOLD`** |
| 同一天样本（新） | `2019-07-11: [SELL, BUY, HOLD]` |
| HOLD 的 `trade_weight` | 全 NaN（417 行） |
| BUY 的 `trade_weight == target_weight` | True（383 行） |
| SELL 的 `trade_weight` | 全 0（373 行） |
| 输出列 == `SIGNAL_COLUMNS` | True |
| 是否残留临时排序列 | 无 |

**结论：工程修改没有改变任何策略决策。**

---

## 7. 真实数据回归与 P0 专项

### 7.1 `verify_real_data.py`

| 项目 | 结果 |
|---|---|
| 数据规模 | 1843 交易日 × 509 只 |
| `generate_signals` 耗时 | 约 1.8 秒 |
| 调仓日数 | 80 |
| 首个调仓日 | 2019-06-13 |
| 调仓间隔 | 恒为 20 个交易日 |
| 平均持仓 | 10.00（最小 10，最大 10） |
| 平均权重和 | 1.0000 |
| 信号构成 | BUY 383 / HOLD 417 / SELL 373 |
| 与研究引擎选股重合率 | 均值 98.2%、中位数 100.0%、最小 75.0% |

### 7.2 `verify_p0_fixes.py`（9/9 通过）

| # | 检查项 | 结果 |
|---|---|---|
| 1 | 全样本与 5 个分段/单年窗口的调仓日完全一致 | ✅ |
| 2 | 分段信号日期集合 = 全样本（80 vs 80） | ✅ |
| 3 | HOLD 的 `trade_weight` 全为 NaN | ✅ |
| 4 | BUY 的 `trade_weight` == `target_weight` | ✅ |
| 5 | SELL 的 `trade_weight` 全为 0 | ✅ |
| 6 | 每期 `target_weight` 之和 = 1 | ✅ |
| 7 | `membership` 含 NaN 时抛出明确错误 | ✅ |
| 8 | 快照展开结果与磁盘矩阵逐格一致 | ✅ |
| 9 | 展开后每个有效交易日恰好 300 只 | ✅ |

---

## 8. 未来函数专项审计

| 风险点 | 处理方式 | 验证测试 |
|---|---|---|
| 使用 T+1 开盘价生成信号 | 模块根本不读开盘价 | `test_22_no_lookahead_by_truncation` |
| 因子使用未来价格 | 全部 `shift()` 向历史取值 | `test_01`、`test_02`、`test_22` |
| 跨时间横截面排名 | `rank(axis=1)` 逐日独立 | `test_03`、`test_04b` |
| 用当前成分股代替历史成分股 | 强制时点矩阵，含 NaN 即报错 | `test_12_membership_nan_raises` |
| 快照用未来信息 | `get_indexer(method="pad")` as-of 展开 | `test_12c_snapshot_expansion_is_asof` |
| 调仓日使用未来信息 | 锚点由完整日历首个可算日决定 | `test_16_*` |
| 复权未来函数 | 要求输入后复权（接口文档明确） | 无法在本模块内测试，属数据层责任 |
| **截断数据后信号是否漂移** | 截断到 T 日，T 日及之前逐行一致 | `test_22_no_lookahead_by_truncation` |

---

## 9. 复现方式

```bash
cd quant_system

# 1) 单元测试（56 项）
python -m pytest tests/test_strategy.py -v

# 2) 改动前后对账（需要真实数据）
python compare_versions.py

# 3) 真实数据回归（需要真实数据）
python verify_real_data.py

# 4) P0 专项验证（需要真实数据）
python verify_p0_fixes.py
```

> 后三个脚本依赖本工作区的 `feasibility_audit/audit_data/`。
> 若该目录不存在，脚本会明确提示"找不到数据"，不会伪造结果。

---

## 10. 未覆盖的部分（如实说明）

1. **与其他成员模块的集成未测试** —— B/C/D/E 的代码未提供。
2. **真实历史成分股的准确性只做了内部一致性比对** —— 无法验证数据源本身是否正确。
3. **成交约束（涨跌停、停牌顺延、整手、费用）不在本模块职责内** —— 属 C。
4. **极端行情未覆盖** —— 如全市场同时停牌、指数数据中断。
5. **并发调用未测试** —— 模块无全局可变状态，理论上安全。
6. **全 A 股规模未实测** —— 当前 509 只 × 1843 天约 1.8 秒。
