# -*- coding: utf-8 -*-
"""B 成员指标计算模块（indicators.py）v1.0.0

定位（重要，请先读）：
    本模块只提供【实验性/辅助性】指标，供小组研究扩展与 D 成员分析时选用，
    【不参与正式策略】。正式策略的两个因子（RS250_skip20 长期动量、
    REV20 短期反转）由 A 成员的 strategy.prepare_factors() 统一计算，
    本模块刻意【不重复实现】，避免出现第二套口径不一致的正式因子
    （分工说明见《沪深300双因子动态选股策略说明书》§10）。

所有函数的共同约定：
    - 输入均为"行=交易日、列=股票代码"的 DataFrame（或同形 Series）；
    - 价格必须是正数（NaN 表示停牌/无行情，自动跳过，不造数）；
    - 输出与输入逐行逐列对齐，历史窗口不足处为 NaN；
    - 全部向量化实现，只依赖 numpy/pandas，不依赖网络。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

__version__ = "1.0.0"

TRADING_DAYS_PER_YEAR = 252  # A股年化惯例


# ======================================================================
# 0. 输入校验（所有指标共用）
# ======================================================================
def _validate_prices(prices: pd.DataFrame, name: str = "prices") -> pd.DataFrame:
    """校验价格矩阵：索引升序唯一无时区，已填值必须为正的有限数。"""
    if not isinstance(prices, (pd.DataFrame, pd.Series)):
        raise TypeError(f"{name}: 需要 DataFrame 或 Series，收到 {type(prices).__name__}")
    idx = prices.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is not None \
            or not idx.is_monotonic_increasing or idx.has_duplicates:
        raise ValueError(f"{name}: 索引必须是升序、唯一、无时区的 DatetimeIndex")
    vals = prices.to_numpy(dtype="float64")
    finite = np.isfinite(vals)
    if finite.any() and (vals[finite] <= 0).any():
        raise ValueError(f"{name}: 价格必须为正数（停牌请填 NaN，不要填 0）")
    return prices.astype("float64")


def _check_window(window: int, min_value: int = 1) -> int:
    if not isinstance(window, (int, np.integer)) or window < min_value:
        raise ValueError(f"window 必须是 ≥{min_value} 的整数，收到 {window!r}")
    return int(window)


# ======================================================================
# 1. 均线类（实验指标 / 市场广度模块的基础件）
# ======================================================================
def sma(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """简单移动平均。窗口不足或窗口内含 NaN（停牌）时结果为 NaN，不做填充。"""
    window = _check_window(window)
    prices = _validate_prices(prices)
    return prices.rolling(window=window, min_periods=window).mean()


def ema(prices: pd.DataFrame, span: int = 20) -> pd.DataFrame:
    """指数移动平均（pandas ewm，adjust=True，初值用首个有效值）。"""
    span = _check_window(span)
    prices = _validate_prices(prices)
    return prices.ewm(span=span, adjust=True).mean()


def distance_to_ma(prices: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """价格相对均线的偏离率 (price / ma - 1)。>0 表示高于均线。

    广度模块（A 的 MarketBreadthOverlay 用"收盘价 > MA20"计数）与
    本指标口径一致，可交叉核对。
    """
    ma = sma(prices, window)
    return prices / ma - 1.0


# ======================================================================
# 2. 市场广度（与 A 的 MarketBreadthOverlay 口径完全一致，供复核/扩展）
# ======================================================================
def ma20_breadth(prices: pd.DataFrame, membership: pd.DataFrame) -> pd.Series:
    """每日市场广度 = 沪深300成分股中「收盘价 > MA20」的比例。

    分母口径（与 A 一致）：只统计【MA20 有效且有收盘价】的成分股；
    停牌、上市不足 20 天的股票不计入分母。
    非（当日）成分股一律不计入。

    返回：索引=交易日、值∈[0,1] 的 Series。
    """
    prices = _validate_prices(prices)
    if not prices.index.equals(membership.index) or list(prices.columns) != list(membership.columns):
        raise ValueError("membership 必须与 prices 同形（索引、列完全一致）")
    above = (distance_to_ma(prices, 20) > 0) & prices.notna()
    denominator = prices.notna() & sma(prices, 20).notna() & membership
    denom_count = denominator.sum(axis=1)
    breadth = above[denominator].sum(axis=1) / denom_count.replace(0, np.nan)
    return breadth.rename("ma20_breadth")


# ======================================================================
# 3. 波动率类（实验指标，研究"高波动股票动量是否更可靠"等课题）
# ======================================================================
def rolling_volatility(prices: pd.DataFrame, window: int = 20,
                       annualize: bool = True) -> pd.DataFrame:
    """滚动日收益率标准差；annualize=True 时按 √252 年化。

    日收益 = 价格环比涨幅；窗口内任一日缺失则该行结果为 NaN。
    """
    window = _check_window(window, 2)
    prices = _validate_prices(prices)
    ret = prices.pct_change(fill_method=None)
    vol = ret.rolling(window=window, min_periods=window).std(ddof=1)
    if annualize:
        vol = vol * np.sqrt(TRADING_DAYS_PER_YEAR)
    return vol


# ======================================================================
# 4. 相对强弱类（实验指标：通用窗口的 RS，不同于 A 的正式因子窗口）
# ======================================================================
def relative_strength(prices: pd.DataFrame, index_close: pd.Series,
                      window: int = 60) -> pd.DataFrame:
    """通用相对强弱 RS = 个股 window 日收益 − 指数 window 日收益。

    注意：这与正式因子 RS250_skip20（250日跳20）窗口不同，仅作研究参考，
    禁止把它当成正式动量因子参与正式回测。
    """
    window = _check_window(window)
    prices = _validate_prices(prices)
    index_close = _validate_prices(index_close, "index_close")
    stock_ret = prices.pct_change(periods=window, fill_method=None)
    index_ret = index_close.pct_change(periods=window, fill_method=None)
    return stock_ret.sub(index_ret, axis=0)


# ======================================================================
# 5. 回撤类（实验指标：刻画个股距离近期高点的深度）
# ======================================================================
def drawdown_from_peak(prices: pd.DataFrame, window: int = 60) -> pd.DataFrame:
    """滚动窗口内「现价/区间最高价 − 1」≤ 0，衡量近端回撤深度。

    与绩效模块（D 的最大回撤指标）不同：这里是个股逐日的实验指标，
    输出矩阵与价格同形；D 的组合级最大回撤请用 D 的 metrics.py。
    """
    window = _check_window(window)
    prices = _validate_prices(prices)
    rolling_max = prices.rolling(window=window, min_periods=window).max()
    return prices / rolling_max - 1.0


# ======================================================================
# 6. 流动性类（实验指标，需要成交额数据，本模块不下载、由调用方传入）
# ======================================================================
def rolling_mean_amount(amount: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """滚动平均成交额（元），衡量流动性的最简口径。

    amount 为"行=交易日、列=股票代码"的成交额矩阵（baostock amount 字段），
    本模块只做计算，不负责下载。
    """
    window = _check_window(window)
    if (amount < 0).to_numpy().any():
        raise ValueError("amount 不能有负数")
    return amount.rolling(window=window, min_periods=window).mean()


def dollar_volume_rank(amount: pd.DataFrame, membership: pd.DataFrame,
                       window: int = 20) -> pd.DataFrame:
    """在【当日成分股】内部，把滚动平均成交额转成百分位排名 (0,1]，越大越活跃。

    仅统计成交额有效的成分股；非成分股或数据缺失输出 NaN。
    排名口径（逐日横截面百分位）与 A 的因子排名方法一致，便于对照研究。
    """
    avg = rolling_mean_amount(amount, window)
    valid = avg.notna() & membership & (avg > 0)
    return avg.where(valid).rank(axis=1, pct=True)
