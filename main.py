# -*- coding: utf-8 -*-
"""
main.py —— 项目统一主程序

=====================================================================
职责：把数据、策略、回测、绩效四个模块串成一条可复现的命令行流水线。
      本文件只包含"集成编排"逻辑，不重写任何策略/成交/指标代码；
      各模块业务实现由对应成员交付，集成阶段未改动。

数据来源：
  real  真实数据（默认）—— 东方财富 HTTP 行情，正式结果输出 data/output_real/
  demo  合成行情对照    —— 仅用于验证引擎跑通，输出 data/output_d/

用法：
  python main.py run --mode real            # 正式：真实数据端到端
  python main.py run --mode demo            # 对照：合成行情端到端
  python main.py test                       # 复现全部单元测试
  python main.py check                      # 交付前自检（契约/文件/一致性）
  python main.py info                       # 打印项目与配置概要

设计要点：
  正式运行使用 StrategyConfig.official()，并在日志与报告中打印
  config.is_official，确保结果可追溯到"正式参数"。
=====================================================================
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

import strategy as S          # noqa: E402  策略层
import backtest as BT         # noqa: E402  回测层
import metrics as M           # noqa: E402  绩效层
import visualization as V     # noqa: E402  绩效层（图表）


VERSION = "1.1.0"
SPLIT_FRACTION = 0.6            # 保留供参考；分割日已改为固定日期 SPLIT_DATE
SPLIT_DATE = "2023-10-11"       # 样本内/样本外分割日，与原报告一致，不随窗口漂移
INITIAL_CAPITAL = 1_000_000.0
REAL_START, REAL_END = "2023-01-01", "2024-12-31"
WARMUP_DAYS = 251


def _banner(title: str) -> None:
    print("=" * 66)
    print(title)
    print("=" * 66)


def _official_config():
    """正式参数配置；打印 is_official 供报告/答辩追溯。"""
    cfg = S.StrategyConfig.official()
    print(f"[config] 策略版本 strategy.py | is_official={cfg.is_official} | "
          f"偏离={cfg.deviations_from_official}")
    if not cfg.is_official:
        raise RuntimeError("正式运行必须使用正式参数配置，拒绝继续")
    return cfg


# ======================================================================
# 1. 端到端流水线
# ======================================================================
def run_pipeline(mode: str = "real") -> int:
    """一键端到端：数据 → 策略 → 回测 → 绩效 → 图表 → 汇总。

    mode: "real" 走 HTTP 真实数据适配层；"demo" 走合成行情演示。
    两种模式共用同一套 A/C/D 代码，差别只在数据入口。
    """
    import pandas as pd

    t0 = time.time()
    if mode not in ("real", "demo"):
        raise ValueError("mode 只能是 real 或 demo")

    is_real = mode == "real"
    out = ROOT / "data" / ("output_real" if is_real else "output_d")
    out.mkdir(parents=True, exist_ok=True)
    tag = "双因子策略（真实）" if is_real else "双因子策略（合成演示）"
    bench_tag = "基准（沪深300）"

    _banner(f"量化交易系统 · 端到端运行（mode={mode}）")
    cfg = _official_config()

    # ---- 1. 数据接入 ----
    if is_real:
        import data_source_http as HTTP
        dl_cfg = HTTP.HttpDataConfig(
            start=REAL_START, end=REAL_END, warmup_days=WARMUP_DAYS)
        market, execution, report = HTTP.build_real_data(dl_cfg)
        (out / "data_quality_report.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8")
        market.close.to_csv(out / "close_adj.csv")
        market.index_close.to_csv(out / "index_close.csv")
    else:
        import demo_run as DEMO
        market, execution, n_rebalance, events = DEMO.make_synthetic_data()
        report = {"数据来源": "合成行情（仅演示，非真实结果）",
                  "调仓次数": n_rebalance, "注入事件": events}
    print(f"[1/7] 数据接入完成：{len(market.calendar)} 交易日 / "
          f"{market.close.shape[1]} 只股票")

    # ---- 2. 回测（内部自动调用策略层 generate_signals）----
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = BT.run_backtest(
            market, execution, config=BT.BacktestConfig(), strategy_config=cfg)

    nav = result.equity_curve["nav"].astype(float)
    nav.index = pd.to_datetime(nav.index)
    bench_px = market.index_close.reindex(nav.index).dropna()
    bench_nav = M.normalize_to_one(bench_px)
    nav = nav.loc[bench_nav.index]
    # 同起点口径：剔除预热期，从预热期末日（首笔信号日）起算。
    # 该日之前策略空仓、净值恒为 1.0，与满仓基准不可比，故不计入绩效区间。
    # 裁剪须同时作用于 nav / bench_nav / bench_px，保证指标表、净值图、买卖点区间一致。
    nav = nav.iloc[WARMUP_DAYS - 1:]
    bench_nav = bench_nav.iloc[WARMUP_DAYS - 1:]
    bench_px = bench_px.loc[bench_nav.index]
    result.trades.to_csv(out / "trade_records.csv", index=False, encoding="utf-8-sig")
    nav.to_csv(out / "nav_curve.csv")
    print(f"[2/7] 回测完成：成交 {len(result.trades)} 笔 / "
          f"净值 {nav.iloc[0]:.4f} → {nav.iloc[-1]:.4f}")

    # ---- 3. 指标与基准对比（作业必报四大指标）----
    table = M.compare_table(nav, bench_nav, name=tag, bench_name=bench_tag)
    table_round = table.copy()
    for col in table_round.columns:
        table_round[col] = table_round[col].map(
            lambda x: f"{x:.4f}" if isinstance(x, float) else x)
    table_round.to_csv(out / "metrics_table.csv", encoding="utf-8-sig")
    (out / "metrics_table.md").write_text(table_round.to_markdown(), encoding="utf-8")
    print("[3/7] 指标对比表：")
    print(table_round.to_string())

    # ---- 4. 样本内 / 样本外 ----
    # 分割日固定为原报告的 2023-10-11，不随窗口裁剪漂移。
    # 若沿用 SPLIT_FRACTION=0.6 按比例重算，裁剪后分割日会漂到 2024-03-08，
    # 样本内结论随之改变，有"挑分割日"之嫌。故固定原分割日、如实披露样本内跑输。
    split_date = (pd.Timestamp(SPLIT_DATE) if pd.Timestamp(SPLIT_DATE) in nav.index
                  else nav.index[int(len(nav) * SPLIT_FRACTION) - 1])  # 演示行情兜底按比例
    parts = M.split_in_out_sample(nav, bench_nav, split_date=split_date)

    def _part_rows(part, seg):
        rows = []
        for who in ("策略", "基准"):
            for k, val in part[who].items():
                rows.append({"样本段": seg, "对象": who, "指标": k,
                             "数值": round(float(val), 4) if val == val else "NaN"})
        for k, val in part["超额"].items():
            rows.append({"样本段": seg, "对象": "超额(策略−基准)", "指标": k,
                         "数值": round(float(val), 4) if val == val else "NaN"})
        return rows

    pd.DataFrame(
        _part_rows(parts["in_sample"], "样本内") +
        _part_rows(parts["out_of_sample"], "样本外")
    ).to_csv(out / "sample_split_metrics.csv", index=False, encoding="utf-8-sig")
    print(f"[4/7] 样本内外：分割日 {split_date.date()} / "
          f"内 {parts['in_days']} 天 / 外 {parts['out_days']} 天")

    # ---- 5. 交易统计 ----
    tstats = M.trade_statistics(result.trades, result.rejected,
                                initial_capital=INITIAL_CAPITAL)
    print(f"[5/7] 交易统计：成交 {tstats.get('成交笔数')} 笔 / "
          f"异常拒单 {tstats.get('拒单笔数（异常口径）')} 笔 / "
          f"费用 {tstats.get('费用合计'):,.2f}")

    # ---- 6. 参数敏感性（仅 demo 或显式请求时跑，真实模式默认跑）----
    grid_w = {"score_weight_momentum": [0.6, 0.7, 0.8, 0.9]}
    grid_r = {"rebalance_days": [10, 20, 40]}

    def run_with(**kwargs):
        c = S.StrategyConfig.experimental(**kwargs)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r = BT.run_backtest(market, execution, strategy_config=c)
        s = r.equity_curve["nav"].astype(float)
        s.index = pd.to_datetime(s.index)
        # 与主结果同口径：剔除预热期，保证敏感性分析与主结果窗口一致
        return s.iloc[WARMUP_DAYS - 1:]

    sens_w = M.param_sensitivity(
        lambda **kw: run_with(**{**kw,
                                 "score_weight_reversal": round(1 - kw["score_weight_momentum"], 6)}),
        grid_w, metric_fn=M.annualized_return)
    sens_r = M.param_sensitivity(run_with, grid_r, metric_fn=M.annualized_return)
    sens_all = pd.concat([
        sens_w.rename(columns={"score_weight_momentum": "参数取值"}).assign(
            参数="动量权重(反转=1−动量)"),
        sens_r.rename(columns={"rebalance_days": "参数取值"}).assign(
            参数="调仓间隔(交易日)")])
    sens_all[["参数", "参数取值", "指标值"]].to_csv(
        out / "sensitivity_results.csv", index=False, encoding="utf-8-sig")
    print("[6/7] 参数敏感性分析完成")

    # ---- 7. 图表 ----
    V.plot_nav_comparison(nav, bench_px, trades=result.trades,
                          save_path=str(out / "nav_comparison.png"))
    V.plot_drawdown(nav, bench_nav, save_path=str(out / "drawdown.png"))
    V.plot_monthly_returns(nav, bench_nav, save_path=str(out / "monthly_returns.png"))
    V.plot_sensitivity(sens_w.rename(columns={"score_weight_momentum": "参数取值"}),
                       x_col="参数取值", ylabel="年化收益率",
                       save_path=str(out / "sensitivity_momentum_weight.png"))
    V.plot_sensitivity(sens_r.rename(columns={"rebalance_days": "参数取值"}),
                       x_col="参数取值", ylabel="年化收益率",
                       save_path=str(out / "sensitivity_rebalance_days.png"))
    print("[7/7] 图表 5 张已生成")

    # ---- 汇总 ----
    mdd = M.max_drawdown_detail(nav)
    summary = {
        "项目": "沪深300双因子动态选股系统",
        "集成版本": f"main.py {VERSION}",
        "运行模式": mode,
        "正式参数": cfg.is_official,
        "数据性质": "真实数据（东方财富 HTTP）" if is_real else "合成行情（仅演示）",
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
    (out / "metrics_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n完成：{time.time() - t0:.1f}s，结果目录 {out}")
    if is_real:
        print("\n注意：成分股使用当前快照固定池，存在幸存者偏差；"
              "报告中须如实声明，正式做法应提供历史时点成分股快照。")
    return 0


# ======================================================================
# 2. 测试与自检
# ======================================================================
def run_tests() -> int:
    """复现全部单元测试（A56 + B33 + C30 + D36 = 155 项）。"""
    _banner("复现全部单元测试")
    return subprocess.call([sys.executable, "-m", "pytest", "tests/", "-v"], cwd=str(ROOT))


def check_delivery() -> int:
    """交付前自检：文件完整性、数据契约、策略参数锁定状态。"""
    import hashlib
    _banner("交付前自检")

    required = [
        "README.md", "requirements.txt", "main.py",
        "strategy.py", "data_loader.py", "indicators.py", "backtest.py",
        "metrics.py", "visualization.py", "data_source_http.py",
        "data/output_real/metrics_summary.json",
        "data/output_real/nav_comparison.png",
        "data/output_real/trade_records.csv",
        "docs/项目技术报告.docx",
    ]
    optional = [
        "docs/STRATEGY_INTERFACE.md", "docs/DATA_SOURCE.md",
        "docs/BACKTEST_INTERFACE.md", "docs/METRICS_INTERFACE.md",
    ]
    missing = [f for f in required if not (ROOT / f).exists()]
    print(f"[文件完整性] {len(required) - len(missing)}/{len(required)} 就位")
    for f in missing:
        print("   缺失:", f)
    absent_opt = [f for f in optional if not (ROOT / f).exists()]
    if absent_opt:
        print(f"[可选文档] {len(absent_opt)} 份未随仓库分发（不影响运行）：",
              "、".join(Path(f).name for f in absent_opt))

    # 契约自检：构造最小合法 MarketData 走一遍策略层的校验
    try:
        import numpy as np
        import pandas as pd
        idx = pd.date_range("2020-01-01", periods=300, freq="B")
        cols = ["000001.SZ", "600000.SH"]
        close = pd.DataFrame(np.linspace(10, 12, 600).reshape(300, 2), index=idx, columns=cols)
        market = S.MarketData(close=close, index_close=pd.Series(3000.0, index=idx),
                              membership=pd.DataFrame(True, index=idx, columns=cols),
                              calendar=idx)
        S.validate_input_data(market)
        print("[契约校验] MarketData 通过 strategy.validate_input_data")
    except Exception as exc:
        print(f"[契约校验] 失败: {exc}")
        missing.append("contract")

    cfg = S.StrategyConfig.official()
    ok = cfg.is_official and not missing
    print(f"[自检结果] {'通过' if ok else '未通过'}")
    return 0 if ok else 1


def show_info() -> int:
    """打印项目与配置概要。"""
    _banner("项目概要")
    cfg = S.StrategyConfig.official()
    print(f"集成版本   : main.py {VERSION}")
    print(f"策略参数   : is_official={cfg.is_official}, 偏离={cfg.deviations_from_official}")
    print(f"模块版本   : metrics {M.METRICS_VERSION} / visualization {V.VISUALIZATION_VERSION}")
    print("模块分工   : 数据 / 策略 / 回测 / 绩效 / 集成（五层解耦）")
    print("数据入口   : real=东方财富HTTP, demo=合成行情")
    print("正式结果   : data/output_real/")
    return 0


# ======================================================================
# CLI
# ======================================================================
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py",
        description="沪深300双因子动态选股系统 · 统一主程序（E 集成与交付）")
    sub = p.add_subparsers(dest="command")
    r = sub.add_parser("run", help="端到端运行流水线")
    r.add_argument("--mode", choices=["real", "demo"], default="real",
                   help="real=真实数据（正式结果）；demo=合成行情（对照）")
    sub.add_parser("test", help="复现全部单元测试")
    sub.add_parser("check", help="交付前自检")
    sub.add_parser("info", help="打印项目概要")
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    cmd = args.command or "info"
    try:
        if cmd == "run":
            return run_pipeline(args.mode)
        if cmd == "test":
            return run_tests()
        if cmd == "check":
            return check_delivery()
        if cmd == "info":
            return show_info()
        parser.error(f"未知命令: {cmd}")
    except Exception as exc:
        print(f"\n[错误] {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
