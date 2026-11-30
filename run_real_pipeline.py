# -*- coding: utf-8 -*-
"""
run_real_pipeline.py ——【已废弃 LEGACY，请勿用于出数】

!! 警告 !!
本脚本保留的是 v1.0.0 的旧口径：全区间 746 个交易日、绩效指标含 251 天
空仓预热期、样本内外按 60% 比例分割。该口径会使超额收益虚高，与正式结论
不符，数字也不可与其他文件对照。

    正式结果请用统一入口：  python main.py run --mode real
    （v1.1.0 口径：绩效区间 2022-12-15 → 2024-12-31，496 个交易日，
      分割日固定 2023-10-11）

为避免误跑覆盖正式结果，本脚本的输出目录已改为 data/output_real_legacy/，
不再写入 data/output_real/。

流程：HTTP真实行情(data_source_http) → C回测(内部调A策略) → D指标/基准对比/
样本内外划分/参数敏感性。

运行方式（仅在需要复核旧口径时使用）：
    python run_real_pipeline.py
"""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import data_source_http as HTTP     # noqa: E402  真实行情适配层
import strategy as S                # noqa: E402
import backtest as BT               # noqa: E402
import metrics as M                 # noqa: E402
import visualization as V           # noqa: E402

OUT = Path(__file__).parent / "data" / "output_real_legacy"
SPLIT_FRACTION = 0.6


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    print("=" * 64)
    print("【LEGACY】真实数据端到端联调（v1.0.0 旧口径，结论不作数）")
    print("  正式结果请运行： python main.py run --mode real")
    print(f"  本次输出目录： {OUT.name}/ （不会覆盖 output_real/）")
    print("=" * 64)

    # ============================================================
    # 1. 真实数据 + 回测（替代合成行情）
    # ============================================================
    cfg = HTTP.HttpDataConfig(
        start="2023-01-01", end="2024-12-31", warmup_days=251)
    market, execution, report = HTTP.build_real_data(cfg)
    (OUT / "data_quality_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    market.close.to_csv(OUT / "close_adj.csv")
    market.index_close.to_csv(OUT / "index_close.csv")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = BT.run_backtest(market, execution, config=BT.BacktestConfig())

    nav = result.equity_curve["nav"].astype(float)
    nav.index = pd.to_datetime(nav.index)
    print(f"\n[1] 回测完成：{len(nav)} 交易日，成交 {len(result.trades)} 笔，"
          f"净值 {nav.iloc[0]:.4f} → {nav.iloc[-1]:.4f}")

    # 基准：沪深300指数，对齐到策略净值交易日并归一化
    bench_px = market.index_close.reindex(nav.index).dropna()
    bench_nav = M.normalize_to_one(bench_px)
    nav = nav.loc[bench_nav.index]

    result.trades.to_csv(OUT / "trade_records.csv", index=False, encoding="utf-8-sig")
    nav.to_csv(OUT / "nav_curve.csv")

    # ============================================================
    # 2. 四大指标 + 基准对比表
    # ============================================================
    table = M.compare_table(nav, bench_nav,
                            name="双因子策略（真实）", bench_name="基准（沪深300）")
    table_round = table.copy()
    for col in table_round.columns:
        table_round[col] = table_round[col].map(
            lambda x: f"{x:.4f}" if isinstance(x, float) else x)
    table_round.to_csv(OUT / "metrics_table.csv", encoding="utf-8-sig")
    (OUT / "metrics_table.md").write_text(table_round.to_markdown(), encoding="utf-8")
    print("\n[2] 绩效指标对比表（真实数据）:")
    print(table_round.to_string())

    # ============================================================
    # 3. 样本内 / 样本外
    # ============================================================
    split_idx = int(len(nav) * SPLIT_FRACTION)
    split_date = nav.index[split_idx - 1]
    parts = M.split_in_out_sample(nav, bench_nav, split_date=split_date)

    def _part_rows(part, tag):
        rows = []
        for who in ("策略", "基准"):
            for k, val in part[who].items():
                rows.append({"样本段": tag, "对象": who, "指标": k,
                             "数值": round(float(val), 4) if val == val else "NaN"})
        for k, val in part["超额"].items():
            rows.append({"样本段": tag, "对象": "超额(策略−基准)", "指标": k,
                         "数值": round(float(val), 4) if val == val else "NaN"})
        return rows

    split_df = pd.DataFrame(
        _part_rows(parts["in_sample"], "样本内") +
        _part_rows(parts["out_of_sample"], "样本外"))
    split_df.to_csv(OUT / "sample_split_metrics.csv", index=False, encoding="utf-8-sig")
    print(f"\n[3] 样本内外（分割日 {split_date.date()}，内 {parts['in_days']} 天 / "
          f"外 {parts['out_days']} 天）")
    print(f"    样本内策略累计 {parts['in_sample']['策略']['累计收益率']:.4f} / "
          f"样本外策略累计 {parts['out_of_sample']['策略']['累计收益率']:.4f}")

    # ============================================================
    # 4. 交易统计
    # ============================================================
    tstats = M.trade_statistics(result.trades, result.rejected,
                                initial_capital=1_000_000.0)
    print(f"\n[4] 交易统计：成交 {tstats.get('成交笔数')} 笔，"
          f"异常拒单 {tstats.get('拒单笔数（异常口径）')} 笔，"
          f"费用 {tstats.get('费用合计'):,.2f}")

    # ============================================================
    # 5. 参数敏感性（正式参数被锁，用 experimental）
    # ============================================================
    grid_weight = {"score_weight_momentum": [0.6, 0.7, 0.8, 0.9]}
    grid_rebalance = {"rebalance_days": [10, 20, 40]}

    def run_with(**kwargs):
        c = S.StrategyConfig.experimental(**kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = BT.run_backtest(market, execution, strategy_config=c)
        s = r.equity_curve["nav"].astype(float)
        s.index = pd.to_datetime(s.index)
        return s

    sens_w = M.param_sensitivity(
        lambda **kw: run_with(**{**kw, "score_weight_reversal": round(1 - kw["score_weight_momentum"], 6)}),
        grid_weight, metric_fn=M.annualized_return)
    sens_r = M.param_sensitivity(run_with, grid_rebalance, metric_fn=M.annualized_return)
    sens_all = pd.concat([
        sens_w.rename(columns={"score_weight_momentum": "参数取值"}).assign(参数="动量权重(反转=1−动量)"),
        sens_r.rename(columns={"rebalance_days": "参数取值"}).assign(参数="调仓间隔(交易日)")])
    sens_all[["参数", "参数取值", "指标值"]].to_csv(
        OUT / "sensitivity_results.csv", index=False, encoding="utf-8-sig")
    print(f"\n[5] 参数敏感性（动量权重4档 × 调仓间隔3档）")
    print(sens_all[["参数", "参数取值", "指标值"]].to_string(index=False))

    # ============================================================
    # 6. 图表
    # ============================================================
    V.plot_nav_comparison(nav, bench_px, trades=result.trades,
                          save_path=str(OUT / "nav_comparison.png"))
    V.plot_drawdown(nav, bench_nav, save_path=str(OUT / "drawdown.png"))
    V.plot_monthly_returns(nav, bench_nav, save_path=str(OUT / "monthly_returns.png"))
    V.plot_sensitivity(sens_w.rename(columns={"score_weight_momentum": "参数取值"}),
                       x_col="参数取值", ylabel="年化收益率",
                       save_path=str(OUT / "sensitivity_momentum_weight.png"))
    V.plot_sensitivity(sens_r.rename(columns={"rebalance_days": "参数取值"}),
                       x_col="参数取值", ylabel="年化收益率",
                       save_path=str(OUT / "sensitivity_rebalance_days.png"))
    print("\n[6] 图表 5 张 → nav_comparison / drawdown / monthly / sensitivity ×2")

    # ============================================================
    # 7. 汇总 JSON
    # ============================================================
    mdd = M.max_drawdown_detail(nav)
    summary = {
        "模块版本": f"metrics {M.METRICS_VERSION} / visualization {V.VISUALIZATION_VERSION}",
        "数据性质": "真实数据（东方财富 HTTP 行情接口，替代 baostock）",
        "数据源报告": report,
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
            "修复日": str(mdd["recovery_date"].date()) if mdd.get("recovery_date") else None,
        },
        "样本内外": {
            "分割日": str(split_date.date()),
            "样本内策略累计": round(parts["in_sample"]["策略"]["累计收益率"], 4),
            "样本外策略累计": round(parts["out_of_sample"]["策略"]["累计收益率"], 4),
            "样本内基准累计": round(parts["in_sample"]["基准"]["累计收益率"], 4),
            "样本外基准累计": round(parts["out_of_sample"]["基准"]["累计收益率"], 4),
        },
        "交易统计": {k: (round(v, 4) if isinstance(v, float) else v)
                     for k, v in tstats.items()},
        "参数敏感性": sens_all[["参数", "参数取值", "指标值"]].to_dict("records"),
        "口径声明": {
            "年化因子": f"{M.TRADING_DAYS_PER_YEAR} 个交易日",
            "夏普无风险利率": "0（课程级简化）",
            "最大回撤符号": "负数（-0.25 表示回撤 25%）",
            "样本内外口径": "每段重新归一化到 1.0 后独立计算",
            "成分股口径": "当前沪深300成分股固定池（存量偏差，须在报告声明）",
            "复权口径": "因子=后复权(fqt=2)；执行=不复权(fqt=0)",
        },
    }
    (OUT / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[7] 汇总完成。总耗时 {time.time()-t0:.1f}s，输出: {OUT.resolve()}")
    print("=" * 64)
    return 0


if __name__ == "__main__":
    sys.exit(main())
