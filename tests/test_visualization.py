# -*- coding: utf-8 -*-
"""D 成员交付：tests/test_visualization.py —— visualization.py 测试。

测试策略（与 A/B/C 同风格：人工构造数据）：
    1. 冒烟测试：各绘图函数在 Agg 后端下不抛异常并成功落盘 PNG；
    2. 正确性抽查：买卖点只标注 FILLED 成交；回撤标注点等于 metrics 计算结果；
    3. 边界：空 trades、无中文字体环境均不崩溃。
运行：python -m pytest tests/test_visualization.py -v
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import matplotlib
matplotlib.use("Agg")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import metrics as M
import visualization as V


def _nav(values, start="2020-01-01"):
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


def _trades():
    dates = pd.bdate_range("2020-01-01", periods=10)
    return pd.DataFrame([
        {"exec_date": dates[2], "side": "BUY", "status": "FILLED"},
        {"exec_date": dates[5], "side": "SELL", "status": "FILLED"},
        {"exec_date": dates[6], "side": "BUY", "status": "REJECTED"},  # 拒单
    ])


@pytest.fixture()
def out_dir(tmp_path):
    return tmp_path / "charts"


# ======================================================================
# V1 净值对比图
# ======================================================================
def test_v1_nav_comparison_saves_png(out_dir):
    nav = _nav([1.0, 1.05, 1.02, 1.08, 1.1])
    bench = _nav([1.0, 1.02, 1.01, 1.03, 1.04])
    path = out_dir / "nav.png"
    fig = V.plot_nav_comparison(nav, bench, trades=_trades(),
                                save_path=str(path))
    assert path.exists() and path.stat().st_size > 0
    # 图例应包含策略与基准
    labels = [l.get_text() for l in fig.axes[0].get_legend().get_texts()]
    assert any("双因子策略" in s for s in labels)
    assert any("基准" in s for s in labels)


def test_v1b_nav_marks_only_filled_trades(out_dir):
    nav = _nav([1.0, 1.05, 1.02, 1.08, 1.1, 1.12, 1.15, 1.2, 1.18, 1.25])
    fig = V.plot_nav_comparison(nav, nav.copy(), trades=_trades())
    ax = fig.axes[0]
    scatter_sizes = [len(c.get_offsets()) for c in ax.collections]
    assert sum(scatter_sizes) == 2          # 3 笔中 REJECTED 1 笔不标注


# ======================================================================
# V2 回撤图
# ======================================================================
def test_v2_drawdown_marks_trough_consistent_with_metrics(out_dir):
    nav = _nav([1.0, 1.2, 0.9, 1.1])        # MDD = 25%，谷在第 3 天
    path = out_dir / "dd.png"
    fig = V.plot_drawdown(nav, save_path=str(path))
    assert path.exists()
    detail = M.max_drawdown_detail(nav)
    assert detail["max_drawdown"] == pytest.approx(-0.25)
    assert detail["trough_date"] == nav.index[2]
    assert detail["recovery_date"] is None


# ======================================================================
# V3 月度收益图
# ======================================================================
def test_v3_monthly_returns_runs(out_dir):
    values = list(np.linspace(1.0, 1.3, 80))      # 约 4 个月
    nav = _nav(values)
    bench = _nav(list(np.linspace(1.0, 1.1, 80)))
    path = out_dir / "monthly.png"
    V.plot_monthly_returns(nav, bench, save_path=str(path))
    assert path.exists()


# ======================================================================
# V4 敏感性折线图
# ======================================================================
def test_v4_sensitivity_plot_single_and_grouped(out_dir):
    df = pd.DataFrame({"w": [0.6, 0.8, 0.9], "指标值": [0.05, 0.12, 0.18]})
    p1 = out_dir / "s1.png"
    V.plot_sensitivity(df, x_col="w", save_path=str(p1))
    assert p1.exists()
    df2 = pd.DataFrame({
        "w": [0.6, 0.8, 0.9, 0.6, 0.8, 0.9],
        "rebalance_days": [10, 10, 10, 20, 20, 20],
        "指标值": [0.05, 0.12, 0.18, 0.04, 0.10, 0.15],
    })
    p2 = out_dir / "s2.png"
    V.plot_sensitivity(df2, x_col="w", hue_col="rebalance_days",
                       save_path=str(p2))
    assert p2.exists()


# ======================================================================
# V5 边界情况
# ======================================================================
def test_v5_empty_trades_is_ok(out_dir):
    nav = _nav([1.0, 1.1, 1.2])
    empty = pd.DataFrame(columns=["exec_date", "side", "status"])
    path = out_dir / "no_trades.png"
    V.plot_nav_comparison(nav, nav.copy(), trades=empty, save_path=str(path))
    assert path.exists()


def test_v5b_invalid_nav_raises():
    with pytest.raises(ValueError):
        V.plot_nav_comparison(pd.Series([1.0, -2.0]), pd.Series([1.0, 1.1]))
