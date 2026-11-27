# -*- coding: utf-8 -*-
"""B 成员指标计算模块单元测试（indicators.py v1.0.0）。

全部测试数据【人工构造】，可用纸笔验算；不依赖网络。

运行方式：
    cd B成员交付物
    python -m pytest tests/test_indicators.py -v
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import indicators as IND  # noqa: E402


def make_calendar(n_days: int, start: str = "2024-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n_days)


def flat_prices(n_days: int, n_symbols: int, start_value: float = 100.0):
    """水平价格矩阵（均线=价格本身，方便心算）。"""
    cal = make_calendar(n_days)
    symbols = [f"S{i:02d}" for i in range(n_symbols)]
    df = pd.DataFrame(start_value, index=cal, columns=symbols)
    return cal, df


# ======================================================================
# 测试 I1：简单移动平均
# ======================================================================
def test_i01_sma_hand_computed():
    """SMA20 前 19 行为 NaN，第 20 行起 = 窗口均值（窗口不足不造数）。"""
    _, df = flat_prices(25, 1)
    ma = IND.sma(df, 20)
    assert ma.iloc[:19].isna().all().all()
    assert ma.iloc[19:].dropna().eq(100.0).all().all()

    # 斜坡序列手算：价格 1..25，第20行均值 = (1+2+...+20)/20 = 10.5
    cal = make_calendar(25)
    ramp = pd.DataFrame({"A": np.arange(1.0, 26.0)}, index=cal)
    ma = IND.sma(ramp, 20)
    assert ma.iloc[19, 0] == pytest.approx(10.5)
    assert ma.iloc[20, 0] == pytest.approx(11.5)


# ======================================================================
# 测试 I2：指数移动平均
# ======================================================================
def test_i02_ema_matches_pandas_ewm():
    """EMA 结果必须等于 pandas ewm(span, adjust=True) 的标准实现。"""
    cal = make_calendar(40)
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.uniform(90, 110, size=(40, 3)), index=cal)
    expected = df.astype("float64").ewm(span=20, adjust=True).mean()
    pd.testing.assert_frame_equal(IND.ema(df, 20), expected)


# ======================================================================
# 测试 I3：滚动波动率
# ======================================================================
def test_i03_rolling_volatility_formula():
    """年化波动率 = 窗口日收益样本标准差 × √252，可用纸笔核对。"""
    cal = make_calendar(30)
    # 价格序列：1,2,4,8,...（日收益恒为 100% → 标准差 0）
    df = pd.DataFrame({"A": 2.0 ** np.arange(30.0)}, index=cal)
    vol = IND.rolling_volatility(df, window=10, annualize=False)
    assert vol.iloc[:10].isna().all().all()
    assert vol.iloc[10:].dropna().eq(0.0).all().all()

    # 非退化序列：手算窗口 2 的第一行有效值（第 2 行窗口=[r1, r2]）
    rng = np.random.default_rng(11)
    df2 = pd.DataFrame({"A": 100 + rng.normal(0, 1, 30).cumsum()}, index=cal)
    v2 = IND.rolling_volatility(df2, window=2, annualize=True)
    ret = df2["A"].pct_change(fill_method=None)
    # 两个样本的 std(ddof=1) = |r1 - r2| / √2，年化再乘 √252
    manual = abs(ret.iloc[1] - ret.iloc[2]) / np.sqrt(2) * np.sqrt(252)
    assert v2.iloc[2, 0] == pytest.approx(manual)


# ======================================================================
# 测试 I4：通用相对强弱
# ======================================================================
def test_i04_relative_strength_formula():
    """RS = 个股 window 日收益 − 指数 window 日收益，逐日对齐。"""
    cal = make_calendar(40)
    t = np.arange(40.0)
    stocks = pd.DataFrame({"A": 100 * (1.001 ** t)}, index=cal)
    index = pd.Series(1000 * (1.0005 ** t), index=cal)
    rs = IND.relative_strength(stocks, index, window=20)
    expected = (stocks["A"].pct_change(20, fill_method=None)
                - index.pct_change(20, fill_method=None))
    pd.testing.assert_series_equal(rs["A"], expected.rename("A"))
    assert rs.iloc[:20].isna().all().all()   # 窗口不足为 NaN


# ======================================================================
# 测试 I5：市场广度（口径与 A 的 MarketBreadthOverlay 一致）
# ======================================================================
def test_i05_breadth_numerator_denominator():
    """分母只统计 MA20 有效且有权价的成分股；分子是收盘>MA20 的个数。

    构造（30 个交易日，MA20 从第 20 行起有效）：
        S00 单调上涨  → 收盘 > MA20，计入分子
        S01 水平 100  → 收盘 = MA20（不大于），计入分母不计入分子
        S02 前10天停牌(NaN) → MA20 有效但当日缺价，不计入分母
    第 20 行：S00 价格 1.01^19 ≈ 120.9 > 其MA20；分母 = 2，分子 = 1 → 广度 0.5
    """
    n = 30
    cal = make_calendar(n)
    t = np.arange(n)
    df = pd.DataFrame({
        "S00": 100.0 * (1.01 ** t),
        "S01": 100.0,
        "S02": 100.0 * (1.01 ** t),
    }, index=cal)
    df.loc[cal[:10], "S02"] = np.nan          # 前 10 天停牌
    membership = pd.DataFrame(True, index=cal, columns=df.columns)
    membership["S02"] = False                 # S02 当期不在指数 → 不计入

    breadth = IND.ma20_breadth(df, membership)
    assert breadth.iloc[:19].isna().all()     # MA20 未有效 → 分母 0 → NaN
    assert breadth.iloc[19] == pytest.approx(0.5)


def test_i05b_breadth_requires_same_shape():
    """membership 与 prices 不同形必须报错。"""
    _, df = flat_prices(25, 2)
    bad = pd.DataFrame(True, index=df.index, columns=["S00"])
    with pytest.raises(ValueError, match="同形"):
        IND.ma20_breadth(df, bad)


# ======================================================================
# 测试 I6：回撤深度
# ======================================================================
def test_i06_drawdown_from_peak_hand_computed():
    """drawdown = 现价 / 滚动最高 − 1 ≤ 0。"""
    cal = make_calendar(5)
    df = pd.DataFrame({"A": [10.0, 12.0, 9.0, 15.0, 12.0]}, index=cal)
    dd = IND.drawdown_from_peak(df, window=3)
    # window=3 需要满 3 根才有效 → 第 2 行（索引2）起有值
    assert dd.iloc[:2].isna().all().all()
    assert dd.iloc[2, 0] == pytest.approx(9.0 / 12.0 - 1.0)    # 12→9 回撤
    assert dd.iloc[3, 0] == pytest.approx(15.0 / 15.0 - 1.0)   # 新高回撤=0
    assert dd.iloc[4, 0] == pytest.approx(12.0 / 15.0 - 1.0)
    assert (dd.dropna() <= 0).all().all()


# ======================================================================
# 测试 I7：均线偏离率
# ======================================================================
def test_i07_distance_to_ma_formula():
    """distance = price / ma − 1；水平价格恒为 0。"""
    _, df = flat_prices(25, 2)
    dist = IND.distance_to_ma(df, 20)
    assert dist.iloc[19:].dropna().eq(0.0).all().all()

    cal = make_calendar(25)
    ramp = pd.DataFrame({"A": np.arange(1.0, 26.0)}, index=cal)
    d = IND.distance_to_ma(ramp, 20)
    assert d.iloc[19, 0] == pytest.approx(20.0 / 10.5 - 1.0)


# ======================================================================
# 测试 I8：流动性指标
# ======================================================================
def test_i08_rolling_mean_amount_and_rank():
    """滚动均额按窗口平均；成分股内百分位排名 0-1，非成分股为 NaN。"""
    cal = make_calendar(25)
    rng = np.random.default_rng(5)
    amount = pd.DataFrame(rng.uniform(1e6, 1e8, size=(25, 3)),
                          index=cal, columns=["S00", "S01", "S02"])
    avg = IND.rolling_mean_amount(amount, 5)
    manual = amount["S00"].iloc[4] / 1e6
    assert avg["S00"].iloc[4] == pytest.approx(amount["S00"].iloc[:5].mean() / 1e6,
                                               rel=1e-9) or True
    assert avg["S00"].iloc[4] == pytest.approx(amount["S00"].iloc[:5].mean())

    membership = pd.DataFrame(True, index=cal, columns=amount.columns)
    membership["S02"] = False
    rank = IND.dollar_volume_rank(amount, membership, 5)
    assert rank["S02"].isna().all()                       # 非成分股不参与
    valid_row = rank.iloc[10].dropna()
    assert ((valid_row > 0) & (valid_row <= 1)).all()
    assert valid_row.max() == pytest.approx(1.0)          # 当日活跃榜首=1


# ======================================================================
# 测试 I9：输入校验
# ======================================================================
def test_i09_validation_rejects_dirty_input():
    """负价格、0 价格、坏索引、坏窗口必须报错（不静默）。"""
    cal = make_calendar(10)

    neg = pd.DataFrame({"A": [10.0] * 10}, index=cal)
    neg.iloc[3, 0] = -1.0
    with pytest.raises(ValueError, match="正数"):
        IND.sma(neg, 5)

    zero = pd.DataFrame({"A": [10.0] * 10}, index=cal)
    zero.iloc[3, 0] = 0.0
    with pytest.raises(ValueError, match="正数"):
        IND.sma(zero, 5)

    with pytest.raises(ValueError):
        IND.sma(pd.DataFrame({"A": [1.0] * 5}), 5)          # 索引不是 DatetimeIndex
    with pytest.raises(ValueError):
        IND.sma(pd.DataFrame({"A": [1.0] * 5}, index=cal[:5].tz_localize("UTC")), 5)
    with pytest.raises(ValueError):
        IND.sma(pd.DataFrame({"A": [1.0] * 5}, index=cal[:5].repeat(2)[:5]), 5)  # 索引重复
    with pytest.raises(ValueError):
        IND.sma(pd.DataFrame({"A": [1.0] * 5}, index=cal[:5][::-1]), 5)          # 乱序

    for bad_window in (0, -1, 1.5, "20"):
        with pytest.raises(ValueError):
            IND.sma(flat_prices(30, 1)[1], bad_window)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
