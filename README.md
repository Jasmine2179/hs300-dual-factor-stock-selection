# 沪深300双因子动态选股量化交易系统

> 五人小组课程项目 · A 策略 / B 数据 / C 回测 / D 绩效 / E 集成交付
> 正式结果：**真实数据**（东方财富 HTTP 行情），累计收益 +19.32% vs 基准 −19.57%，超额 +38.89%（E 集成复跑，2026-11-27）

一个可运行的命令行量化交易系统：**真实历史行情 → 双因子选股信号 → T+1 成交模拟 → 绩效与基准对比 → 图表输出**。
核心策略与回测逻辑自行实现，数据接入 / 策略 / 回测 / 绩效四层解耦，附 155 项可复跑单元测试。

---

## 1. 一分钟复现

```bash
# 环境
python -m pip install -r requirements.txt

# 端到端跑通（真实数据，联网；约 600 次 HTTP 请求，视网络数分钟）
python main.py run --mode real

# 合成行情对照（无需联网，秒级）
python main.py run --mode demo

# 复现全部 155 项测试
python main.py test

# 交付自检 / 项目概要
python main.py check
python main.py info
```

正式结果落在 `data/output_real/`，对照结果落在 `data/output_d/`。

---

## 2. 系统架构与模块分工

```
              ┌──────────────────────────────────────────┐
              │  main.py  ← E：统一入口 / 编排 / 自检       │
              └───────────────────┬──────────────────────┘
                                  │
   数据接入 ──► B: data_loader.py / D: data_source_http.py
   (真实行情)      ↓ MarketData + ExecutionData
   策略信号 ──► A: strategy.py  ← 因子 / 排名 / 买卖信号
                  ↓ signals (SELL→BUY→HOLD)
   回测引擎 ──► C: backtest.py  ← T+1 开盘撮合 / 费用 / 涨跌停
                  ↓ nav / trades / rejected
   绩效分析 ──► D: metrics.py + visualization.py
                  ↓ 指标表 / 净值对比图 / 敏感性
   结果输出 ──► data/output_real/
```

| 成员 | 分工 | 主要文件 | 版本 |
|---|---|---|---|
| A | 策略设计 | `strategy.py`、`docs/STRATEGY_INTERFACE.md` | v2.1.0 |
| B | 数据与因子 | `data_loader.py`、`indicators.py`、`docs/DATA_SOURCE.md` | v1.0.0 |
| C | 回测引擎 | `backtest.py`、`docs/BACKTEST_INTERFACE.md` | v1.0.0 |
| D | 绩效分析 | `metrics.py`、`visualization.py`、`data_source_http.py` | v1.0.0 |
| E | 集成与交付 | `main.py`、本 README、`requirements.txt` | v1.0.0 |

A/B/C 源码及测试文件在 D 交付包与本仓库间 **md5 完全一致**，E 未改动任何上游代码；
E 的工作是补上**统一入口、依赖清单、复现说明、交付自检与整合报告**。

---

## 3. 策略逻辑（正式参数，锁定不可改）

- **股票池**：沪深300成分股
- **长期动量** `RS250_skip20`：个股 t−250→t−20 收益 − 指数同期收益
- **短期反转** `REV20`：−（个股近 20 日收益 − 指数近 20 日收益）
- **综合评分**：`Score = 0.8 × Rank(动量) + 0.2 × Rank(反转)`（横截面百分位）
- **选股**：排名前 10 买入；已持有排名 ≤30 继续持有；跌出 30 卖出；最多 10 只
- **调仓**：每 20 个交易日；新开仓等权 1/N，HOLD 不交易
- **成交**：T+1 开盘，先卖后买；涨跌停 / 停牌 / 整手 / 佣金 / 印花税 / 过户费 / 滑点全部模拟

`StrategyConfig.official()` 强制锁定核心参数，任何偏离即报错；
`main.py` 每次运行打印 `is_official=True`，确保报告结论可追溯。
详细公式与协作契约见 `docs/沪深双因子动态选股策略说明书.docx` 与 `docs/STRATEGY_INTERFACE.md`。

---

## 4. 数据来源与口径

| 用途 | 来源 | 口径 |
|---|---|---|
| 个股后复权收盘价（因子） | 东方财富 K 线 `fqt=2` | 后复权，避免前复权改写历史造成未来函数 |
| 个股不复权 open/close/preclose（成交） | 东方财富 K 线 `fqt=0` | 贴近真实成交价 |
| 沪深300指数（基准） | 东方财富 `secid=1.000300` | 收盘价，归一化至 1.0 起算 |
| 沪深300成分股（股票池） | akshare `index_stock_cons` | **当前快照**（见下方局限） |
| 涨跌停价 / 停牌 | 复用 B 的 `compute_limit_prices` + 成交量为 0 判停牌 | 与 B/C 口径一致 |

回测区间 2023-01-01 ~ 2024-12-31（含 251 交易日预热），实际 746 个交易日 / 286 只有效股票，
收盘价缺失率 1.54%。数据质量报告见 `data/output_real/data_quality_report.json`。

> **为何不用 baostock**：baostock 走私有 TCP 协议（10030 端口），在受限网络握手被拦截；
> 东方财富标准 HTTPS 接口可用。D 新增 HTTP 适配层绕开该问题，A/C/D 代码零改动。
> B 的 `data_loader.py` 原始方案（baostock）完整保留，依赖也保留在 requirements 中。

---

## 5. 正式结果（真实数据）

| 指标 | 双因子策略 | 基准（沪深300） | 超额 |
|---|---:|---:|---:|
| 累计收益率 | **+19.32%** | −19.57% | **+38.89%** |
| 年化收益率 | +6.16% | −7.10% | +13.26% |
| 年化波动率 | 26.19% | 18.68% | — |
| 最大回撤 | −38.55% | −37.86% | — |
| 夏普比率 | +0.24 | −0.38 | — |

> **两个版本的差异如实说明**：D 交付时（2026-11-27 17:02）结果为 +19.63% / 超额 +39.20%（286 只股票、3 笔拒单）；
> E 集成复跑（2026-11-27 21:04，同一脚本重新联网抓数）为 +19.32% / 超额 +38.89%（287 只股票、4 笔拒单）。
> 差异来自**成分股快照随时间刷新**（当前名单固定池策略）与行情接口的实时性，策略代码与参数完全未改。
> 这一差异恰好印证了下方"幸存者偏差"局限——建议提交前统一采用同一次运行的结果，并在报告中说明。

- 样本内（至 2023-10-11）策略 −14.73%，样本外 +42.32%（D 版；E 复跑版见 `metrics_summary.json`）；
- 成交 224 笔，异常拒单 3–4 笔，费用约 13,200 元（占初始资金 1.32%）；
- 参数敏感性：动量权重 0.6→0.9 年化约 1.2%→8.6%（单调递增）；调仓间隔 10/20/40 日 → 约 7.5%/6.2%/0.2%。

完整明细见 `docs/项目技术报告.md` 与 `data/output_real/metrics_summary.json`；
图件：`nav_comparison.png`（归一化净值+买卖点）、`drawdown.png`、`monthly_returns.png`、`sensitivity_*.png`。

---

## 6. 已知局限（答辩须主动说明）

1. **成分股幸存者偏差**：股票池用**当前**沪深300成分股固定池回测历史，
   历史上被调出的股票未纳入，结果方向可信但幅度偏乐观。
   正式做法应从中证官网导出历史时点成分股快照，交给 A 的
   `build_membership_from_snapshots(snapshots, calendar, columns=close.columns)` 做 as-of 展开。
2. **停牌判定简化**：以"成交量为 0"近似停牌，未接专门停牌/ST 标记接口。
3. **夏普比率 rf=0**：课程级简化，可通过 `sharpe_ratio(rf_annual=...)` 调整。
4. **预热期空仓**：策略需 251 交易日预热，预热段净值为 1.0 水平线，属策略设计非缺陷。
5. **盘中涨跌停**：仅在开盘价判定，盘中触及涨跌停近似处理。
6. **样本外分割比例**：当前 60% 分位，口径已在报告中注明。

---

## 7. AI 辅助开发声明（按课程要求如实说明）

本项目允许使用 AI 编程智能体辅助开发，课程要求"任何 AI 辅助生成的部分需如实说明"。

- **A / B / C / D** 均在各自交付文档中设有 AI 辅助说明专章，写明所用智能体、辅助环节与本人验收情况；
- A 另附 `docs/A_设计过程与AI辅助说明.docx`，列出 Jegadeesh & Titman (1993)、Jegadeesh (1990) 论文，以及 `kszach/factor-backtest`、Microsoft Qlib 等参考来源，并说明"参考的是思想与思路，最终参数由自己实验确定"；
- 未直接套用任何他人仓库充当成果，核心策略与回测逻辑自行实现；
- 全部 155 项测试期望值为手算或契约推导，可纸笔验算。

逐条核对结果见 `docs/项目技术报告.docx` 第 1.5 节。

---

## 8. 仓库结构

```
quant300_dual_factor/
├── main.py                       # E：统一入口（run / test / check / info）
├── requirements.txt              # E：依赖清单
├── README.md                     # E：本文件
├── strategy.py                   # A：策略与信号
├── data_loader.py                # B：baostock 数据接入（原始方案）
├── indicators.py                 # B：实验指标
├── backtest.py                   # C：回测引擎
├── metrics.py                    # D：绩效指标
├── visualization.py              # D：图表
├── data_source_http.py           # D：真实行情 HTTP 适配层
├── run_real_pipeline.py          # D：真实数据脚本（main.py 的等价入口）
├── run_d_pipeline.py             # D：合成数据脚本
├── demo_run.py                   # C：合成行情数据生成
├── tests/                        # 155 项单元测试
├── docs/                         # 各组接口/说明文档 + 策略说明书 + 技术报告
└── data/
    ├── output_real/              # ✅ 正式结果（真实数据）
    └── output_d/                 # 合成演示对照
```
