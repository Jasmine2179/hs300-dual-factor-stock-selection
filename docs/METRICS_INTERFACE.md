# 绩效分析接口说明（METRICS_INTERFACE）

> **D 成员交付** · `metrics.py` **v1.0.0** ｜ `visualization.py` **v1.0.0**
> 本文档说明绩效分析模块的职责边界、指标口径、核心函数签名与输入输出，
> 是 E（主控集成）对接 D 模块的依据，与 A 的《STRATEGY_INTERFACE》、
> C 的《BACKTEST_INTERFACE》§1（"指标计算 D"）不冲突。更新日期：2026-11-27

---

## 0. 一句话理解

D 负责"把净值变成结论"：接收 C 的净值曲线与交易记录、B 的基准指数价格，
计算作业硬性要求的**四大指标**（累计收益率、年化收益率、最大回撤、夏普比率），
完成**基准对比、超额收益、样本内/样本外、参数敏感性分析**，
并绘制**归一化净值对比图（标注关键买卖点）**。D 不产生信号、不模拟成交、
不重复计算 C 已给出的资金账目。

```
B: index_close（基准价） ──┐
C: nav / trades / rejected ──┴──► D: metrics.py ──► 指标表 / 对比表 / 样本内外
                                    visualization.py ──► 净值对比图 / 回撤图 / 敏感性图
                                            │
                                            └──► E: main.py / 技术报告 / PPT
```

---

## 1. 职责边界

| 环节 | 负责方 | 说明 |
|---|---|---|
| 交易信号 | A | D 只消费信号表中的 `target_weight`/`reason` 做展示，不重算因子 |
| 成交与记账 | C | C 输出 `nav`（首日=1.0，无 NaN）与 14 列交易/拒单记录 |
| **指标计算** | **D** | 四大指标、基准对比、超额、样本内外、参数敏感性 |
| **图表** | **D** | 归一化净值对比+买卖点、回撤曲线、月度收益、敏感性折线 |
| 主控 | E | 串联调用；报告需引用 D 的口径声明（§4） |

---

## 2. 输入契约（来自 C / B）

| 输入 | 来源 | 格式要求 |
|---|---|---|
| `nav` | C `BacktestResult.equity_curve["nav"]` | pd.Series；DatetimeIndex；正值；无 NaN（C 已保证） |
| `bench_nav` / `index_close` | B `MarketData.index_close` | 与 nav 同交易日轴；D 内部用 `normalize_to_one` 归一化到 1.0 |
| `trades` / `rejected` | C `BacktestResult.trades / rejected` | 14 列（TRADE_COLUMNS）；可为 None |
| `sensitivity df` | D `metrics.param_sensitivity` 输出 | DataFrame（参数列 + 指标值列） |

**对齐规则**：`excess_vs_benchmark` 会自动按日期交集对齐策略与基准，
重叠 < 2 天直接报错；`normalize_to_one` 保证基准与策略均从 1.0 起算（作业口径）。

---

## 3. 核心函数与输入输出（E 对接速查表）

### metrics.py

| 函数 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `validate_nav(nav)` | 净值 Series | 校验后的 Series | NaN/非正/重复索引直接报错（防御式，同 A/B/C 风格） |
| `normalize_to_one(prices)` | 价格 Series | 首日=1.0 的 Series | 作业要求的归一化口径 |
| `cumulative_return(nav)` | 净值 | float | 累计收益率（0.1758 = +17.58%） |
| `annualized_return(nav)` | 净值 | float | 几何年化，年化因子 252 |
| `annualized_volatility(nav)` | 净值 | float | 日收益 std × √252；样本 <3 天返回 NaN（降级不报错） |
| `max_drawdown(nav)` | 净值 | float | **负数**（-0.25 = 回撤 25%） |
| `max_drawdown_detail(nav)` | 净值 | dict | 附峰/谷/修复日期（报告叙述用） |
| `sharpe_ratio(nav, rf_annual=0)` | 净值 | float | (年化−rf)/年化波动；rf 默认 0（课程级简化） |
| `compute_metrics(nav, name)` | 净值 | OrderedDict | 四大指标+波动率+交易日数，一键汇总 |
| `excess_vs_benchmark(nav, bench)` | 两净值 | OrderedDict | 累计/年化超额（算术差）+ 几何超额倍数 |
| `compare_table(nav, bench)` | 两净值 | DataFrame | **指标对比表**（策略/基准/超额三列，可直接进报告） |
| `split_in_out_sample(nav, bench, split_date)` | 两净值+分割日 | dict | 样本内外各自**重新归一化到 1.0** 独立计算（标准样本外口径） |
| `trade_statistics(trades, rejected, initial_capital)` | C 的两张表 | OrderedDict | 成交/费用/拒单统计；**拒单率已排除 no_trade_weight**（按 C 契约 §7.5） |
| `param_sensitivity(run_one, grid, metric_fn)` | 回测闭包+参数网格 | DataFrame | 敏感性助手；E/答辩演示可直接复用 |

### visualization.py

| 函数 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `plot_nav_comparison(nav, bench_px, trades, save_path)` | 净值+基准价+成交表 | Figure/PNG | **作业硬性图**：双曲线归一化至 1.0 + 买卖点标注（买入红▲/卖出绿▼，仅 FILLED） |
| `plot_drawdown(nav, bench_nav, save_path)` | 净值 | Figure/PNG | 水下曲线，自动标注最大回撤点 |
| `plot_monthly_returns(nav, bench, save_path)` | 两净值 | Figure/PNG | 月度收益对比（定位超额来源月份） |
| `plot_sensitivity(df, x_col, value_col, hue_col, save_path)` | 敏感性表 | Figure/PNG | 参数敏感性折线（支持多组线） |

字体：自动探测 Noto CJK / 微软雅黑 / 苹方；找不到回退英文标签并告警（不中断）。

---

## 4. 口径声明（技术报告必须原样引用的 6 条）

1. **年化因子 252 个交易日**（A 股惯例）；
2. **夏普比率**无风险利率默认 0——课程级简化，可通过 `rf_annual` 调整；
3. **最大回撤返回负数**（-0.25 表示 25%）；
4. **样本内/外**每段重新归一化到 1.0 后独立计算；
5. **拒单率**已排除 `no_trade_weight`（HOLD 不交易是契约要求的正确行为）；
6. **参数敏感性用 `StrategyConfig.experimental`** 构造（A 的正式参数锁定设计），
   其中动量权重 0.8 档为正式参数对照组，其余档位结论**不构成正式策略结论**。

---

## 5. 演示输出（data/output_d/）

| 文件 | 内容 |
|---|---|
| `metrics_table.csv` / `.md` | 策略 vs 基准指标对比表 |
| `sample_split_metrics.csv` | 样本内/外全量指标明细 |
| `sensitivity_results.csv` | 动量权重 4 档 × 调仓间隔 3 档年化收益 |
| `metrics_summary.json` | 汇总（含口径声明），E 直接引用 |
| `nav_comparison.png` | 归一化净值对比 + 108 笔买卖点 |
| `drawdown.png` | 回撤曲线（标注 MDD 点） |
| `monthly_returns.png` | 月度收益对比 |
| `sensitivity_*.png` | 两张敏感性折线 |

---

## 6. 测试与复现

```bash
cd quant_system
python -m pytest tests/test_metrics.py tests/test_visualization.py -v   # 30 项
python run_d_pipeline.py        # 端到端演示（合成行情）
```

全组合计 **149 项测试通过**（A 56 + B 33 + C 30 + D 30）。

---

## 7. AI 辅助开发说明（按作业要求如实声明）

本模块在 WorkBuddy 智能体辅助下开发：指标公式为教科书标准定义
（几何年化、√252 年化波动、峰谷比回撤、经典夏普），
接口设计与 A 的《STRATEGY_INTERFACE》、C 的《BACKTEST_INTERFACE》对齐；
买卖点配色采用 A 股"红买绿卖"习惯。全部代码由本人理解并验收，
30 项测试均可用纸笔验算（测试期望值均为手算结果）。

## 8. 待确认 / 未完成事项（如实说明）

1. **真实数据重跑**：当前演示输出基于合成行情；接真实数据后重跑
   `run_d_pipeline.py` 即得正式结果（代码零改动，仅换数据入口）；
2. **无风险利率**：目前 rf=0；若答辩要求更严谨，可改为同期 1 年期国债收益率，
   只需在调用 `sharpe_ratio`/`compute_metrics` 时传 `rf_annual`；
3. **样本外分割比例**：演示用 60% 分位分割；正式报告建议改为
   "按时间中点"或与 A/C 商定统一口径后固定；
4. **敏感性只覆盖 2 个参数**（动量权重、调仓间隔）；正式参数表中其余参数
   （top_n_buy/top_n_hold/max_positions）如需扩展，直接往
   `param_sensitivity` 的 grid 里加即可，但结论仍属实验性质；
5. **开源借鉴记录**：指标实现为教科书公式，无 GitHub 借鉴；
   如课程要求填写，可注明"指标定义参考 anyquant/quantstats 的公开文档口径"。
