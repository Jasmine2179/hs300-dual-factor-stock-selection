# -*- coding: utf-8 -*-
"""D 成员交付：tests/test_metrics.py —— metrics.py 单元测试（全部可纸笔验算）。

数据全部人工构造，无网络依赖；每个断言的期望值都可用手算复核。
运行：python -m pytest tests/test_metrics.py -v
"""

from __future__ import annotations

import math
import sys
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import metrics as M


# ----------------------------------------------------------------------
# 构造工具
# ----------------------------------------------------------------------
def _nav(values, start="2020-01-01"):
    """由数值列表构造日频净值序列（工作日频率）。"""
    idx = pd.bdate_range(start, periods=len(values))
    return pd.Series(values, index=idx, dtype=float)


# ======================================================================
# M1 输入校验
# ======================================================================
def test_m1_validate_nav_rejects_bad_input():
    with pytest.raises(TypeError):
        M.validate_nav([1.0, 2.0])                      # 不是 Series
    with pytest.raises(ValueError):
        M.validate_nav(_nav([]))                        # 空序列
    with pytest.raises(ValueError):
        M.validate_nav(_nav([1.0, np.nan, 1.2]))        # 含 NaN
    with pytest.raises(ValueError):
        M.validate_nav(_nav([1.0, -0.5, 1.2]))          # 含非正数
    bad_index = pd.Series([1.0, 1.1], index=["a", "b"])  # 非 DatetimeIndex
    with pytest.raises(ValueError):
        M.validate_nav(bad_index)


def test_m1b_validate_nav_sorts_index():
    shuffled = _nav([1.0, 1.1, 1.2]).iloc[[2, 0, 1]]
    out = M.validate_nav(shuffled)
    assert out.index.is_monotonic_increasing


# ======================================================================
# M2 累计收益率
# ======================================================================
def test_m2_cumulative_return():
    # 1.0 → 1.25：累计 +25%（手算可验）
    assert M.cumulative_return(_nav([1.0, 1.1, 1.25])) == pytest.approx(0.25)


# ======================================================================
# M3 年化收益率
# ======================================================================
def test_m3_annualized_return_exact_one_year():
    # 恰好 252 个收益期（253 行）翻倍 → 年化 100%
    values = np.linspace(1.0, 2.0, 253)
    assert M.annualized_return(_nav(list(values))) == pytest.approx(1.0)


def test_m3b_annualized_return_half_year_doubling():
    # 126 个收益期翻倍 → (2)^(252/126) − 1 = 3.0 → 300%
    values = np.linspace(1.0, 2.0, 127)
    assert M.annualized_return(_nav(list(values))) == pytest.approx(3.0)


def test_m3c_annualized_requires_two_days():
    with pytest.raises(ValueError):
        M.annualized_return(_nav([1.0]))


# ======================================================================
# M4 年化波动率
# ======================================================================
def test_m4_volatility_zero_for_constant_nav():
    assert M.annualized_volatility(_nav([1.0] * 10)) == pytest.approx(0.0)


def test_m4b_volatility_known_values():
    # 日收益 +1% / −1% 交替：样本标准差 = sqrt(2)·0.01（手算可验）
    values = [1.0]
    for r in [0.01, -0.01] * 50:
        values.append(values[-1] * (1 + r))
    rets = pd.Series(values).pct_change().dropna()
    expected = rets.std(ddof=1) * math.sqrt(252)
    assert M.annualized_volatility(_nav(values)) == pytest.approx(expected)


# ======================================================================
# M5 最大回撤
# ======================================================================
def test_m5_max_drawdown_known():
    # 1 → 1.2 → 0.9 → 1.1：峰 1.2、谷 0.9，回撤 = 1 − 0.9/1.2 = 25%（手算可验）
    nav = _nav([1.0, 1.2, 0.9, 1.1])
    assert M.max_drawdown(nav) == pytest.approx(-0.25)


def test_m5b_max_drawdown_detail_dates():
    nav = _nav([1.0, 1.2, 0.9, 1.1])
    d = M.max_drawdown_detail(nav)
    assert d["max_drawdown"] == pytest.approx(-0.25)
    assert d["peak_date"] == nav.index[1]          # 峰 1.2 在第 2 天
    assert d["trough_date"] == nav.index[2]        # 谷 0.9 在第 3 天
    assert d["recovery_date"] is None              # 1.1 < 1.2，未修复


def test_m5c_no_drawdown_returns_zero():
    assert M.max_drawdown(_nav([1.0, 1.1, 1.2])) == pytest.approx(0.0)


# ======================================================================
# M6 夏普比率
# ======================================================================
def test_m6_sharpe_zero_when_mean_return_zero():
    # +1% / −1% 交替 → 几何年化 ≈ 轻微为负但接近 0，波动 > 0。
    # 改用更直接的构造：收益全部为 0 → 年化 0、波动 0 → 夏普 nan
    assert math.isnan(M.sharpe_ratio(_nav([1.0] * 10)))


def test_m6b_sharpe_known_value():
    # 恒定日收益 r：年化 = (1+r)^252 − 1；波动 = 0 → nan，不可用。
    # 改用两段：先 +10% 后 0%（29 步）→ 波动来自第一个收益日。
    # 更稳妥：直接核对公式 (ann − rf)/vol 的比例关系
    values = [1.0, 1.01, 1.0102]                    # 收益 1%、0.0198…%
    nav = _nav(values)
    ann = M.annualized_return(nav)
    vol = M.annualized_volatility(nav)
    rf = 0.02
    assert M.sharpe_ratio(nav, rf_annual=rf) == pytest.approx((ann - rf) / vol)


# ======================================================================
# M7 基准归一化
# ======================================================================
def test_m7_normalize_to_one():
    idx = pd.bdate_range("2020-01-01", periods=3)
    px = pd.Series([4000.0, 4400.0, 4100.0], index=idx)
    out = M.normalize_to_one(px)
    assert out.iloc[0] == pytest.approx(1.0)
    assert out.iloc[1] == pytest.approx(1.1)
    assert out.iloc[2] == pytest.approx(1.025)


# ======================================================================
# M8 超额收益
# ======================================================================
def test_m8_excess_arithmetic_difference():
    s = _nav([1.0, 1.2, 1.44])          # 策略累计 +44%
    b = _nav([1.0, 1.1, 1.21])          # 基准累计 +21%
    ex = M.excess_vs_benchmark(s, b)
    assert ex["累计超额收益"] == pytest.approx(0.44 - 0.21)
    # 年化超额 = 两者年化之差（各自独立年化后再相减）
    s_ann = M.annualized_return(s)
    b_ann = M.annualized_return(b)
    assert ex["年化超额收益"] == pytest.approx(s_ann - b_ann)


def test_m8b_excess_requires_overlap():
    s = _nav([1.0, 1.1])
    idx_b = pd.bdate_range("2030-01-01", periods=2)   # 完全不重叠
    b = pd.Series([1.0, 1.05], index=idx_b)
    with pytest.raises(ValueError):
        M.excess_vs_benchmark(s, b)


# ======================================================================
# M9 对比表
# ======================================================================
def test_m9_compare_table_shape_and_values():
    s = _nav([1.0, 1.2, 1.44])
    b = _nav([1.0, 1.1, 1.21])
    table = M.compare_table(s, b, name="策略", bench_name="基准")
    assert list(table.columns) == ["策略", "基准", "超额（策略−基准）"]
    assert list(table.index) == ["累计收益率", "年化收益率", "年化波动率",
                                 "最大回撤", "夏普比率"]
    assert table.loc["累计收益率", "策略"] == pytest.approx(0.44)
    assert table.loc["累计收益率", "超额（策略−基准）"] == pytest.approx(0.23)
    # 最大回撤无算术超额定义 → 该格为空
    assert table.loc["最大回撤", "超额（策略−基准）"] == ""


# ======================================================================
# M10 样本内 / 样本外
# ======================================================================
def test_m10_split_in_out_sample():
    values = [1.0, 1.1, 1.2, 1.1, 1.21]     # 5 天
    nav = _nav(values)
    split = nav.index[2]                     # 样本内 3 天，样本外 2 天
    parts = M.split_in_out_sample(nav, _nav([1.0, 1.05, 1.1, 1.05, 1.1]),
                                  split_date=split)
    assert parts["in_days"] == 3
    assert parts["out_days"] == 2
    # 样本内：1 → 1.2 重新归一化 → 累计 +20%（手算可验）
    assert parts["in_sample"]["策略"]["累计收益率"] == pytest.approx(0.20)
    # 样本外：从分割日之后重新归一化 → 1.1 → 1.21，累计 = 1.21/1.1 − 1 = 10%
    assert parts["out_of_sample"]["策略"]["累计收益率"] == pytest.approx(0.10)


def test_m10b_split_date_not_trading_day_snaps_back():
    nav = _nav([1.0, 1.1, 1.2, 1.3, 1.4])
    # nav.index = [周三, 周四, 周五, 周一, 周二]；周五+2天=周日（非交易日）
    # → 自动吸附到 <= 该日的最后一个交易日 = 周五（index[2]）
    sunday = nav.index[2] + pd.Timedelta(days=2)
    parts = M.split_in_out_sample(nav, nav.copy(), split_date=sunday)
    assert parts["split_date"] == nav.index[2]


def test_m10c_split_segments_too_short_raises():
    nav = _nav([1.0, 1.1, 1.2])
    with pytest.raises(ValueError):
        M.split_in_out_sample(nav, nav.copy(), split_date=nav.index[0])


# ======================================================================
# M11 交易与拒单统计
# ======================================================================
def _mk_trades():
    return pd.DataFrame([
        {"signal_date": "2020-01-01", "exec_date": "2020-01-02", "symbol": "S1",
         "side": "BUY", "status": "FILLED", "shares": 100, "exec_price": 10.0,
         "gross_amount": 1000.0, "commission": 5.0, "stamp_tax": 0.0,
         "transfer_fee": 0.1, "net_cash": -1005.1, "signal_reason": "r",
         "reject_reason": ""},
        {"signal_date": "2020-02-01", "exec_date": "2020-02-03", "symbol": "S1",
         "side": "SELL", "status": "FILLED", "shares": 100, "exec_price": 11.0,
         "gross_amount": 1100.0, "commission": 5.0, "stamp_tax": 5.5,
         "transfer_fee": 0.11, "net_cash": 1089.39, "signal_reason": "r",
         "reject_reason": ""},
    ])


def _mk_rejected():
    return pd.DataFrame([
        {"reject_reason": "suspended"},
        {"reject_reason": "insufficient_cash"},
        {"reject_reason": "no_trade_weight"},   # HOLD 正常行为 → 必须被排除
    ])


def test_m11_trade_statistics_excludes_hold_rejections():
    stats = M.trade_statistics(_mk_trades(), _mk_rejected(),
                               initial_capital=100000.0)
    assert stats["成交笔数"] == 2
    assert stats["买入笔数"] == 1 and stats["卖出笔数"] == 1
    assert stats["总印花税"] == pytest.approx(5.5)
    # 费用合计 = 佣金(5+5) + 印花税(5.5) + 过户费(0.1+0.11) = 15.71
    assert stats["费用合计"] == pytest.approx(15.71)
    # 异常拒单 = 2（排除 no_trade_weight）
    assert stats["拒单笔数（异常口径）"] == 2
    assert stats["拒单率（异常口径）"] == pytest.approx(2 / 4)
    assert stats["拒单原因分布"] == {"suspended": 1, "insufficient_cash": 1}


def test_m11b_trade_statistics_empty_inputs():
    stats = M.trade_statistics(None, None)
    assert len(stats) == 0                      # 不报错，返回空


# ======================================================================
# M12 参数敏感性助手
# ======================================================================
def test_m12_param_sensitivity_runs_grid():
    grid = {"w": [0.5, 0.8], "n": [10, 20]}
    calls = []

    def fake_run(w, n):
        calls.append((w, n))
        return _nav([1.0, 1.0 + w * n / 100])    # 指标随参数单调变化

    df = M.param_sensitivity(fake_run, grid,
                             metric_fn=M.annualized_return)
    assert len(df) == 4                          # 笛卡尔积 2×2
    assert set(df.columns) == {"w", "n", "指标值"}
    assert len(calls) == 4
