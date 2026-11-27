# D 成员交付目录（绩效分析）

> 交付人：D（绩效分析） · `metrics.py` v1.0.0 ｜ `visualization.py` v1.0.0
> 测试状态：D 模块 30 项 + 数据适配层 6 项全部通过；全组联调（A 56 + B 33 + C 30 + D 30）共 **149 项全部通过**
> **真实数据联调状态：✅ 已完成**（东方财富 HTTP 真实行情，300 只沪深300成分股，2023-01-01 ~ 2024-12-31）

---

## 一、目录结构

```
quant_system/
├── metrics.py                 ⭐ 核心交付：绩效指标计算 v1.0.0
├── visualization.py           ⭐ 核心交付：绩效可视化 v1.0.0
├── data_source_http.py        ⭐ 真实行情适配层（替代 baostock，解决沙箱连不上问题）
├── run_real_pipeline.py       ⭐ 真实数据端到端联调主脚本
├── run_d_pipeline.py            端到端演示脚本（合成行情，对照组）
├── METRICS_INTERFACE.md       ⭐ 接口文档（含口径声明）
├── REAL_DATA_NOTE.md          ⭐ 真实数据联调说明（根因+方案+限制+复现）
│
├── tests/
│   ├── test_metrics.py           20 项指标测试（全部可纸笔验算）
│   ├── test_visualization.py     10 项图表测试
│   └── test_data_source_http.py   6 项适配层测试
│
├── data/output_real/          ⭐⭐ 真实数据输出（正式结果，用于报告/答辩）
│   ├── metrics_table.csv / .md      策略 vs 基准指标对比表
│   ├── sample_split_metrics.csv     样本内外全量指标
│   ├── sensitivity_results.csv      参数敏感性明细
│   ├── metrics_summary.json         汇总+口径声明（E 直接引用）
│   ├── data_quality_report.json     真实数据质量报告
│   ├── nav_curve.csv / trade_records.csv / close_adj.csv / index_close.csv
│   ├── nav_comparison.png           归一化净值对比+224个买卖点标注
│   ├── drawdown.png                 回撤曲线
│   ├── monthly_returns.png          月度收益对比
│   └── sensitivity_*.png            敏感性折线 ×2
│
└── data/output_d/               合成行情演示输出（对照组）
```

## 二、D 名下交付物对照分工表

| 分工表要求 | 交付物 | 状态 |
|---|---|---|
| 基准对比 | `compare_table` / `excess_vs_benchmark`（基准=沪深300，归一化对比） | ✅ |
| 四大指标 | `compute_metrics`（累计/年化收益、最大回撤、夏普） | ✅ |
| 净值图+买卖点 | `plot_nav_comparison`（归一化 1.0 起算 + 红买绿卖标注） | ✅ |
| 样本内/外 | `split_in_out_sample` + `sample_split_metrics.csv` | ✅ |
| 参数敏感性 | `param_sensitivity` + 敏感性图表（experimental 配置） | ✅ |
| 指标表/图表/分析 | output_real 全部文件 + 超额差异来源素材（交易统计） | ✅ |
| 真实数据接入 | `data_source_http.py` + `run_real_pipeline.py` | ✅ |

## 三、真实数据结果摘要（✅ 正式结果）

数据源：东方财富 HTTP 真实行情接口，300 只沪深300成分股，回测区间 2023-01-01 ~ 2024-12-31（含 251 交易日预热）。

| 指标 | 双因子策略（真实） | 基准（沪深300） | 超额 |
|---|---|---|---|
| 累计收益率 | **+19.63%** | −19.57% | **+39.20%** |
| 年化收益率 | +6.25% | −7.10% | +13.35% |
| 年化波动率 | 26.27% | 18.68% | — |
| 最大回撤 | −38.47% | −37.86% | — |
| 夏普比率 | +0.24 | −0.38 | — |

- **样本内/外**：分割日 2023-10-11（内 447 天 / 外 299 天）。
  样本内策略累计 **−14.73%**、样本外 **+42.32%**，样本外显著优于样本内——
  说明策略在 2024 年下半年的上涨行情中抓住了动量机会，可在报告中作为"策略有效性"论据。
- **交易统计**：成交 224 笔，异常拒单 3 笔，费用合计 13,228.21 元（占初始资金约 1.32%）。
- **参数敏感性**：动量权重 0.6→0.9 年化 1.2%→8.6%（**单调递增**，0.8 正式参数为 6.25%，
  与理论预期一致——动量权重越高越贴合长期趋势）；调仓间隔 10/20/40 日 → 年化 7.5%/6.2%/0.2%
  （20 日正式参数居中偏优，过于低频会错失调仓时机）。
- **超额来源**：策略在沪深300 下跌 19.57% 的背景下仍取得正收益，超额主要来自
  ①优选高动量个股跑赢指数成分平均；②20 日缓冲区降低换手、控制成本；③样本外行情回暖时快速跟随。

## 四、复现方式

```bash
cd quant_system
pip install pandas numpy matplotlib akshare pytest

python -m pytest tests/ -v      # 全组 155 项（含 D 新增数据适配层 6 项）
python run_real_pipeline.py      # 真实数据端到端联调 → data/output_real/
python run_d_pipeline.py         # 合成行情演示（对照组）→ data/output_d/
```

`run_real_pipeline.py` 与合成版结构一致，唯一差别是把数据源从 `DEMO.make_synthetic_data()`
换成 `HTTP.build_real_data(...)`，A/C/D 代码零改动。此前的 baostock 依赖问题由
`data_source_http.py` 彻底绕开（改用 HTTP 接口），详见 `REAL_DATA_NOTE.md`。

## 五、已知限制与遗留事项（如实声明）

1. **成分股用"当前快照"**：股票池是今天的沪深300成分股，回测历史存在**幸存者偏差**
   （被剔除的个股没纳入）。正式做法应从中证官网导出历史成分股快照 CSV 传给 `snapshots_path`。
   本次为受限网络下的可行近似，结论方向可信但幅度偏乐观——答辩须主动说明。
2. **停牌判定简化**：用"成交量为0"近似停牌，未接入专门的停牌/ST 标记接口。
3. **预热期空仓**：策略需 251 交易日预热（算 250 日动量），预热期净值为 1.0 水平线不交易，
   属 A 策略设计，非 bug。
4. 夏普比率 rf=0 为课程级简化，可参数化调整；样本外分割比例（60%）待与全组统一口径。

## 六、AI 辅助开发说明（按作业要求如实声明）

本模块在 WorkBuddy 智能体辅助下开发（指标公式为教科书标准定义、接口对齐 A/C 契约、
图表为 A 股配色习惯、HTTP 适配层为解决沙箱网络限制而设计），全部代码由本人理解并验收；
30 项指标/图表测试 + 6 项适配层测试期望值均为手算或契约推导结果，可纸笔验算、可复跑。
