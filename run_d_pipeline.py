# -*- coding: utf-8 -*-
"""D 成员端到端演示脚本（run_d_pipeline.py）——【已废弃 LEGACY】

!! 警告 !!
本脚本保留的是 v1.0.0 的旧口径：绩效指标含 251 天空仓预热期、样本内外按
60% 比例分割。合成行情仅用于验证引擎连通性，其数字**不作为任何结论**。

    正式结果请用统一入口：  python main.py run --mode demo

为避免误跑覆盖对照结果，本脚本输出目录已改为 data/output_d_legacy/，
不再写入 data/output_d/。

流程：合成行情 → run_backtest 回测 → 指标计算 / 基准对比 /
样本内外划分 / 参数敏感性分析。

运行方式：
    python run_d_pipeline.py
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import strategy as S          # noqa: E402
import backtest as BT         # noqa: E402
import demo_run as DEMO       # noqa: E402  复用 C 的合成数据构造
import metrics as M           # noqa: E402  D 的指标模块
import visualization as V     # noqa: E402  D 的可视化模块

OUT_DIR = Path(__file__).parent / "data" / "output_d_legacy"

# 样本内外分割：用 60% 分位交易日（真实数据时建议按时间中点或业务约定）
SPLIT_FRACTION = 0.6


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 64)
    print("【LEGACY】合成行情端到端演示（v1.0.0 旧口径，结论不作数）")
    print("  正式演示请运行： python main.py run --mode demo")
    print(f"  本次输出目录： {OUT_DIR.name}/ （不会覆盖 output_d/）")
    print("=" * 64)

    # ============================================================
    # 1. 数据与回测（B 的合成行情 → C 的回测引擎）
    # ============================================================
    market, execution, n_rebalance, events = DEMO.make_synthetic_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")          # 实验参数告警在敏感性分析中集中声明
        result = BT.run_backtest(market, execution, config=BT.BacktestConfig())

    nav = result.equity_curve["nav"].astype(float)       # 策略净值（首日=1.0）
    nav.index = pd.to_datetime(nav.index)

    # 基准：B 提供的沪深300指数收盘价，对齐到策略净值的交易日并归一化
    bench_px = market.index_close.reindex(nav.index).dropna()
    bench_nav = M.normalize_to_one(bench_px)
    nav = nav.loc[bench_nav.index]                       # 按基准有效日对齐

    print("===== D 绩效分析流水线（合成行情演示）=====")
    print(f"[1] 回测完成：{len(nav)} 个交易日，调仓 {n_rebalance} 次，"
          f"注入事件 {len(events)} 个")

    # ============================================================
    # 2. 四大指标 + 基准对比表
    # ============================================================
    table = M.compare_table(nav, bench_nav,
                            name="双因子策略", bench_name="基准（沪深300）")
    table_round = table.copy()
    for col in table_round.columns:
        table_round[col] = table_round[col].map(
            lambda x: f"{x:.4f}" if isinstance(x, float) else x)
    table_round.to_csv(OUT_DIR / "metrics_table.csv", encoding="utf-8-sig")
    (OUT_DIR / "metrics_table.md").write_text(
        table_round.to_markdown(), encoding="utf-8")
    print("[2] 指标对比表 → metrics_table.csv / metrics_table.md")
    print(table_round.to_string())

    # ============================================================
    # 3. 样本内 / 样本外
    # ============================================================
    split_idx = int(len(nav) * SPLIT_FRACTION)
    split_date = nav.index[split_idx - 1]
    parts = M.split_in_out_sample(nav, bench_nav, split_date=split_date)

    def _part_rows(part: dict, tag: str) -> list:
        rows = []
        for who in ("策略", "基准"):
            for k, val in part[who].items():
                rows.append({"样本段": tag, "对象": who, "指标": k,
                             "数值": round(float(val), 4) if val == val else "NaN"})
        for k, val in part["超额"].items():
            rows.append({"样本段": tag, "对象": "超额(策略−基准)", "指标": k,
                         "数值": round(float(val), 4) if val == val else "NaN"})
        return rows

    split_rows = _part_rows(parts["in_sample"], "样本内") + \
        _part_rows(parts["out_of_sample"], "样本外")
    split_df = pd.DataFrame(split_rows)
    split_df.to_csv(OUT_DIR / "sample_split_metrics.csv",
                    index=False, encoding="utf-8-sig")
    print(f"[3] 样本内外（分割日 {split_date.date()}，内 {parts['in_days']} 天 / "
          f"外 {parts['out_days']} 天）→ sample_split_metrics.csv")

    # ============================================================
    # 4. 交易与拒单统计（超额差异来源分析素材）
    # ============================================================
    tstats = M.trade_statistics(result.trades, result.rejected,
                                initial_capital=1_000_000.0)
    print(f"[4] 交易统计：成交 {tstats.get('成交笔数')} 笔，"
          f"异常拒单 {tstats.get('拒单笔数（异常口径）')} 笔，"
          f"费用合计 {tstats.get('费用合计'):,.2f}")

    # ============================================================
    # 5. 参数敏感性分析（正式参数被 A 锁定 → 必须用 StrategyConfig.experimental）
    # ============================================================
    grid_weight = {"score_weight_momentum": [0.6, 0.7, 0.8, 0.9]}
    grid_rebalance = {"rebalance_days": [10, 20, 40]}

    def run_with(**kwargs) -> pd.Series:
        cfg = S.StrategyConfig.experimental(**kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = BT.run_backtest(market, execution, strategy_config=cfg)
        s = r.equity_curve["nav"].astype(float)
        s.index = pd.to_datetime(s.index)
        return s

    sens_w = M.param_sensitivity(
        lambda **kw: run_with(**{**kw, "score_weight_reversal": round(1 - kw["score_weight_momentum"], 6)}),
        grid_weight, metric_fn=M.annualized_return)
    sens_w["指标名"] = "年化收益率"
    # 注：0.8 即正式参数（对照组），其余为实验参数

    sens_r = M.param_sensitivity(run_with, grid_rebalance,
                                 metric_fn=M.annualized_return)
    sens_r["指标名"] = "年化收益率"
    sens_all = pd.concat([sens_w.rename(columns={"score_weight_momentum": "参数取值"}).assign(参数="动量权重(反转=1−动量)"),
                          sens_r.rename(columns={"rebalance_days": "参数取值"}).assign(参数="调仓间隔(交易日)")])
    sens_all[["参数", "参数取值", "指标值", "指标名"]].to_csv(
        OUT_DIR / "sensitivity_results.csv", index=False, encoding="utf-8-sig")
    print("[5] 参数敏感性（动量权重 4 档 × 调仓间隔 3 档）→ sensitivity_results.csv")
    print(sens_all[["参数", "参数取值", "指标值"]].to_string(index=False))

    # ============================================================
    # 6. 图表（作业硬性要求：归一化净值对比 + 买卖点标注）
    # ============================================================
    V.plot_nav_comparison(nav, bench_px, trades=result.trades,
                          save_path=str(OUT_DIR / "nav_comparison.png"))
    V.plot_drawdown(nav, bench_nav,
                    save_path=str(OUT_DIR / "drawdown.png"))
    V.plot_monthly_returns(nav, bench_nav,
                           save_path=str(OUT_DIR / "monthly_returns.png"))
    V.plot_sensitivity(sens_w.rename(columns={"score_weight_momentum": "参数取值"}),
                       x_col="参数取值", ylabel="年化收益率",
                       save_path=str(OUT_DIR / "sensitivity_momentum_weight.png"))
    V.plot_sensitivity(sens_r.rename(columns={"rebalance_days": "参数取值"}),
                       x_col="参数取值", ylabel="年化收益率",
                       save_path=str(OUT_DIR / "sensitivity_rebalance_days.png"))
    print("[6] 图表 5 张 → nav_comparison / drawdown / monthly_returns / sensitivity ×2")

    # ============================================================
    # 7. 汇总 JSON（E 整合与报告引用）
    # ============================================================
    mdd = M.max_drawdown_detail(nav)
    summary = {
        "模块版本": f"metrics {M.METRICS_VERSION} / visualization {V.VISUALIZATION_VERSION}",
        "数据性质": "合成行情演示（接真实数据后重跑本脚本即得正式结果）",
        "回测区间": [str(nav.index[0].date()), str(nav.index[-1].date())],
        "交易日数": int(len(nav)),
        "策略指标": {k: round(float(v), 4) if v == v else None
                     for k, v in M.compute_metrics(nav).items()},
        "基准指标": {k: round(float(v), 4) if v == v else None
                     for k, v in M.compute_metrics(bench_nav).items()},
        "超额收益": {k: round(float(v), 4)
                     for k, v in M.excess_vs_benchmark(nav, bench_nav).items()},
        "最大回撤详情": {
            "回撤": round(mdd["max_drawdown"], 4),
            "峰值日": str(mdd["peak_date"].date()),
            "谷底日": str(mdd["trough_date"].date()),
            "修复日": str(mdd["recovery_date"].date()) if mdd["recovery_date"] else None,
        },
        "样本内外": {
            "分割日": str(split_date.date()),
            "样本内策略年化": round(parts["in_sample"]["策略"]["年化收益率"], 4),
            "样本外策略年化": round(parts["out_of_sample"]["策略"]["年化收益率"], 4),
            "样本内基准年化": round(parts["in_sample"]["基准"]["年化收益率"], 4),
            "样本外基准年化": round(parts["out_of_sample"]["基准"]["年化收益率"], 4),
        },
        "交易统计": {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in tstats.items()},
        "参数敏感性": sens_all[["参数", "参数取值", "指标值"]].to_dict("records"),
        "口径声明": {
            "年化因子": f"{M.TRADING_DAYS_PER_YEAR} 个交易日",
            "夏普无风险利率": "0（课程级简化，可用 rf_annual 参数调整）",
            "最大回撤符号": "负数（-0.25 表示回撤 25%）",
            "样本内外口径": "每段重新归一化到 1.0 后独立计算",
            "拒单率口径": "已排除 no_trade_weight（HOLD 不交易属正常行为）",
            "参数敏感性": "实验参数经 StrategyConfig.experimental 构造，非正式策略结论",
        },
    }
    (OUT_DIR / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")
    print("[7] 汇总 → metrics_summary.json")
    print(f"===== 完成，全部输出位于 {OUT_DIR.name}/（旧口径，结论不作数）=====")
    return 0


if __name__ == "__main__":
    sys.exit(main())
