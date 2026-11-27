# -*- coding: utf-8 -*-
"""D 成员交付：visualization.py —— 绩效可视化模块 v1.0.0

职责：
    消费 C 的净值/交易记录 + B 的基准指数价格，产出作业硬性要求的图表：
    1. 归一化净值对比图（策略与基准都从 1.0 起算）+【关键买卖点标注】；
    2. 回撤曲线图（策略 vs 基准的水下曲线）；
    3. 月度收益对比柱状图；
    4. 参数敏感性折线图（配合 metrics.param_sensitivity 使用）。

约定：
    - 图表保存为 PNG（save_path 不传则只返回 figure，不落盘）；
    - 买卖点取自 C 的 trade_records：exec_date + side，
      【买入 = 红色▲，卖出 = 绿色▼】（A 股习惯：红涨绿跌，买入推涨、卖出压跌），
      只标注 FILLED 成交，拒单不标注；
    - 中文字体：自动探测 Noto CJK / 微软雅黑 / 苹方等，找不到时回退英文标签
      并发 RuntimeWarning（不中断）。

运行测试：
    python -m pytest tests/test_visualization.py -v
"""

from __future__ import annotations

import math
import os
import warnings
from typing import Optional

import matplotlib
matplotlib.use("Agg")            # 无显示环境（服务器/CI）也能出图
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from metrics import daily_returns, normalize_to_one, validate_nav

__all__ = [
    "VISUALIZATION_VERSION",
    "plot_nav_comparison",
    "plot_drawdown",
    "plot_monthly_returns",
    "plot_sensitivity",
]

VISUALIZATION_VERSION = "1.0.0"

# A 股配色习惯：买入红、卖出绿；策略红、基准灰蓝
COLOR_STRATEGY = "#C0392B"
COLOR_BENCH = "#2C5F8A"
COLOR_BUY = "#D62728"
COLOR_SELL = "#2CA02C"


# ======================================================================
# 中文字体探测
# ======================================================================
def _setup_chinese_font() -> Optional[str]:
    """探测并设置可用的中文字体，返回字体名；找不到返回 None（回退英文）。"""
    candidates = [
        # Windows 常见
        "Microsoft YaHei", "SimHei", "PingFang SC",
        # macOS 常见
        "Hiragino Sans GB", "STHeiti",
        # Linux（Noto CJK）
        "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Zen Hei",
    ]
    available = {f.name for f in matplotlib.font_manager.fontManager.ttflist}
    # Linux 上 .ttc 可能未注册，尝试手动注册 Noto CJK
    for path in (
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
        "/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc",
    ):
        if os.path.exists(path):
            try:
                matplotlib.font_manager.fontManager.addfont(path)
                available.update(
                    f.name for f in matplotlib.font_manager.fontManager.ttflist)
            except Exception:
                pass
    for name in candidates:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            plt.rcParams["axes.unicode_minus"] = False
            return name
    return None


_FONT = _setup_chinese_font()


def _label(zh: str, en: str) -> str:
    """有中文字体用中文，没有则回退英文并只提示一次。"""
    if _FONT:
        return zh
    if not getattr(_label, "_warned", False):
        warnings.warn("未找到中文字体，图表标签回退为英文（可安装 Noto CJK 后重跑）",
                      RuntimeWarning)
        _label._warned = True
    return en


def _save(fig: plt.Figure, save_path: Optional[str]) -> plt.Figure:
    if save_path:
        path = os.fspath(save_path)
        os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
        fig.savefig(path, dpi=150, bbox_inches="tight")
    return fig


# ======================================================================
# 图 1：归一化净值对比 + 买卖点标注（作业硬性要求图）
# ======================================================================
def plot_nav_comparison(nav: pd.Series,
                        bench_nav: pd.Series,
                        trades: Optional[pd.DataFrame] = None,
                        title: str = "",
                        save_path: Optional[str] = None,
                        bench_name: str = "基准（沪深300）",
                        strategy_name: str = "双因子策略") -> plt.Figure:
    """归一化净值对比图：策略与基准均归一化至 1.0 起算，并标注关键买卖点。

    输入：
        nav       : 策略净值 Series（index=交易日）
        bench_nav : 基准价格/净值 Series（内部自动归一化到 1.0）
        trades    : C 的成交记录 DataFrame（列需含 exec_date/side/status），
                    传 None 则不标注买卖点
        title     : 图表标题（默认自动拼一个）
        save_path : PNG 保存路径（None = 只返回 figure）
        bench_name / strategy_name : 图例名称
    输出：
        matplotlib.figure.Figure（已保存/可 plt.show()）
    """
    nav = normalize_to_one(validate_nav(nav, "nav"))
    bench = normalize_to_one(validate_nav(bench_nav, "bench_nav"))

    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.plot(nav.index, nav.values, color=COLOR_STRATEGY, lw=1.6,
            label=f"{strategy_name}（归一化）")
    ax.plot(bench.index, bench.values, color=COLOR_BENCH, lw=1.3, alpha=0.9,
            label=f"{bench_name}（归一化）")

    # ---- 关键买卖点标注（仅 FILLED 成交）----
    n_marks = 0
    if trades is not None and len(trades) > 0:
        t = trades.copy()
        t["exec_date"] = pd.to_datetime(t["exec_date"])
        filled = t[t["status"] == "FILLED"]
        for side, color, marker, zh in (
            ("BUY", COLOR_BUY, "^", "买入"),
            ("SELL", COLOR_SELL, "v", "卖出"),
        ):
            pts = filled[filled["side"] == side]
            if len(pts) == 0:
                continue
            dates = pts["exec_date"]
            # 取执行日当天的策略净值作为 y 坐标；缺失（非交易日等）就近对齐
            y = nav.reindex(dates, method="nearest").values
            ax.scatter(dates, y, marker=marker, s=46, color=color,
                       edgecolors="white", linewidths=0.6, zorder=5,
                       label=f"{zh}点（{len(pts)}笔）")
            n_marks += len(pts)

    final_nav = float(nav.iloc[-1])
    final_bench = float(bench.iloc[-1])
    suffix = (f"  |  期末净值：策略 {final_nav:.3f} vs 基准 {final_bench:.3f}"
              f"  |  买卖点 {n_marks} 笔")
    ax.set_title((title or _label("策略 vs 基准 归一化净值对比", "Normalized NAV")) + suffix,
                 fontsize=12)
    ax.set_ylabel(_label("净值（期初 = 1.0）", "NAV (start = 1.0)"))
    ax.set_xlabel(_label("日期", "Date"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9)
    fig.autofmt_xdate()
    return _save(fig, save_path)


# ======================================================================
# 图 2：回撤曲线（水下图）
# ======================================================================
def plot_drawdown(nav: pd.Series,
                  bench_nav: Optional[pd.Series] = None,
                  save_path: Optional[str] = None,
                  bench_name: str = "基准（沪深300）") -> plt.Figure:
    """回撤曲线图：逐日回撤（相对历史峰值的跌幅），直观展示最大回撤发生区间。

    输入：
        nav       : 策略净值 Series
        bench_nav : 基准净值（可选，叠加对比）
        save_path : PNG 保存路径（None = 只返回 figure）
    输出：
        matplotlib.figure.Figure
    """
    def _dd(s: pd.Series) -> pd.Series:
        s = normalize_to_one(validate_nav(s))
        return s / s.cummax() - 1.0

    fig, ax = plt.subplots(figsize=(11, 4))
    ax.fill_between(nav.index, _dd(nav) * 100, 0, color=COLOR_STRATEGY,
                    alpha=0.45, label=_label("策略回撤", "Strategy DD"))
    ax.plot(nav.index, _dd(nav) * 100, color=COLOR_STRATEGY, lw=1.0)
    if bench_nav is not None:
        ax.plot(bench_nav.index, _dd(bench_nav) * 100, color=COLOR_BENCH,
                lw=1.0, alpha=0.85, label=bench_name + _label("回撤", " DD"))

    strat_dd = _dd(nav)
    trough = strat_dd.idxmin()
    mdd = float(strat_dd.min()) * 100
    ax.annotate(_label(f"最大回撤 {mdd:.1f}%\n({trough.date()})",
                       f"MDD {mdd:.1f}%"),
                xy=(trough, float(strat_dd.min()) * 100),
                xytext=(10, -12), textcoords="offset points",
                fontsize=9, color=COLOR_STRATEGY,
                arrowprops=dict(arrowstyle="->", color=COLOR_STRATEGY, lw=0.8))

    ax.set_title(_label("回撤曲线（相对历史峰值，% ）", "Drawdown (%)"))
    ax.set_ylabel(_label("回撤 %", "Drawdown %"))
    ax.set_xlabel(_label("日期", "Date"))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.grid(alpha=0.3)
    ax.legend(loc="lower left", fontsize=9)
    fig.autofmt_xdate()
    return _save(fig, save_path)


# ======================================================================
# 图 3：月度收益对比
# ======================================================================
def plot_monthly_returns(nav: pd.Series,
                         bench_nav: pd.Series,
                         save_path: Optional[str] = None,
                         bench_name: str = "基准（沪深300）") -> plt.Figure:
    """月度收益对比柱状图（策略 vs 基准），帮助定位超额收益的来源月份。

    输入：
        nav / bench_nav : 净值序列（内部各自归一化后按月重采样）
        save_path : PNG 保存路径
    输出：
        matplotlib.figure.Figure
    """
    def _monthly(s: pd.Series) -> pd.Series:
        s = normalize_to_one(validate_nav(s))
        return s.resample("ME").last().pct_change().dropna() * 100

    m_s = _monthly(nav)
    m_b = _monthly(bench_nav)
    joined = pd.concat([m_s.rename("s"), m_b.rename("b")], axis=1).dropna()

    fig, ax = plt.subplots(figsize=(12, 4.5))
    x = np.arange(len(joined))
    width = 0.4
    ax.bar(x - width / 2, joined["s"], width, color=COLOR_STRATEGY,
           alpha=0.85, label=_label("策略", "Strategy"))
    ax.bar(x + width / 2, joined["b"], width, color=COLOR_BENCH,
           alpha=0.85, label=bench_name)
    ax.set_xticks(x[:: max(1, len(joined) // 18)])
    ax.set_xticklabels(
        [d.strftime("%Y-%m") for d in joined.index][:: max(1, len(joined) // 18)],
        rotation=45, ha="right", fontsize=8)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_title(_label("月度收益对比（%）", "Monthly Returns (%)"))
    ax.set_ylabel(_label("月收益 %", "Return %"))
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=9)
    return _save(fig, save_path)


# ======================================================================
# 图 4：参数敏感性折线
# ======================================================================
def plot_sensitivity(df: pd.DataFrame,
                     x_col: str,
                     value_col: str = "指标值",
                     hue_col: Optional[str] = None,
                     ylabel: str = "",
                     save_path: Optional[str] = None) -> plt.Figure:
    """参数敏感性折线图：横轴=参数取值，纵轴=指标值（可多组线对比）。

    输入：
        df       : metrics.param_sensitivity 的输出 DataFrame
        x_col    : 横轴参数列名（如 score_weight_momentum）
        value_col: 指标列名（默认 "指标值"）
        hue_col  : 可选分组列（如另一个参数 rebalance_days，每组一条线）
        ylabel   : 纵轴标签
        save_path: PNG 保存路径
    输出：
        matplotlib.figure.Figure
    """
    fig, ax = plt.subplots(figsize=(8, 4.5))
    if hue_col and hue_col in df.columns:
        for key, sub in df.groupby(hue_col):
            sub = sub.sort_values(x_col)
            ax.plot(sub[x_col], sub[value_col], marker="o",
                    label=f"{hue_col}={key}")
        ax.legend(fontsize=9)
    else:
        sub = df.sort_values(x_col)
        ax.plot(sub[x_col], sub[value_col], marker="o", color=COLOR_STRATEGY)
    ax.set_xlabel(x_col)
    ax.set_ylabel(ylabel or value_col)
    ax.set_title(_label(f"参数敏感性：{x_col} → {ylabel or value_col}",
                        f"Sensitivity of {x_col}"))
    ax.grid(alpha=0.3)
    return _save(fig, save_path)
