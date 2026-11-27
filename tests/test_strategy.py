# -*- coding: utf-8 -*-
"""A 成员策略模块单元测试（第二轮审查后重写）。

覆盖任务要求的 23 项测试，另加本轮 P0 修复的专项测试。

运行方式：
    cd quant_system
    python -m pytest tests/test_strategy.py -v

测试数据全部为人工构造，可用纸笔验算。
"""

from __future__ import annotations

import os
import sys
import warnings

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import strategy as S  # noqa: E402


# ======================================================================
# 构造人工行情的工具
# ======================================================================
def make_market(
    n_days: int = 320,
    symbols=None,
    membership_from: int = 0,
    index_daily_return: float = 0.0002,
    style: str = "monotonic",
):
    """构造一份结果可预测的合成行情。

    style="monotonic"：每只股票按固定日收益率单调上涨，
                       编号越大涨得越快 → 排名长期稳定，几乎不产生卖出。
    style="rotating" ：价格按不同相位的正弦波波动，
                       排名周期性轮换 → 会产生真实的买入和卖出，
                       用来测试"同一调仓日既有 SELL 又有 BUY"的排序。

    参数
    ----
    n_days              : 交易日数量
    symbols             : 股票代码列表（默认 S00..S14）
    membership_from     : 第几行开始算成分股
    index_daily_return  : 指数日收益率（monotonic 模式用）
    style               : 行情形态
    """
    if symbols is None:
        symbols = [f"S{i:02d}" for i in range(15)]
    calendar = pd.bdate_range("2020-01-01", periods=n_days)
    t = np.arange(n_days)

    price_data = {}
    if style == "monotonic":
        for i, symbol in enumerate(symbols):
            daily_rate = 0.0005 * (i + 1)
            price_data[symbol] = 100.0 * (1.0 + daily_rate) ** t
    elif style == "rotating":
        for i, symbol in enumerate(symbols):
            phase = 2.0 * np.pi * i / max(len(symbols), 1)
            price_data[symbol] = 100.0 * (1.0 + 0.30 * np.sin(2 * np.pi * t / 40.0 + phase))
    else:
        raise ValueError(f"未知 style: {style}")

    close = pd.DataFrame(price_data, index=calendar)

    if style == "monotonic":
        index_close = pd.Series(1000.0 * (1.0 + index_daily_return) ** t, index=calendar)
    else:
        index_close = pd.Series(1000.0 * (1.0 + 0.05 * np.sin(2 * np.pi * t / 80.0)),
                                index=calendar)

    membership = pd.DataFrame(False, index=calendar, columns=symbols)
    membership.iloc[membership_from:] = True

    return S.MarketData(close=close, index_close=index_close,
                        membership=membership, calendar=calendar)


def reference_momentum(close_values, index_values, t, lookback=250, skip=20):
    """独立参考实现：直接用数组下标取值，不经过 pandas 的 shift。"""
    if t - lookback < 0:
        return np.nan
    stock_return = close_values[t - skip] / close_values[t - lookback] - 1.0
    index_return = index_values[t - skip] / index_values[t - lookback] - 1.0
    return stock_return - index_return


def reference_reversal(close_values, index_values, t, window=20):
    if t - window < 0:
        return np.nan
    stock_return = close_values[t] / close_values[t - window] - 1.0
    index_return = index_values[t] / index_values[t - window] - 1.0
    return -(stock_return - index_return)


def one_day_frames(n_symbols: int = 40):
    """构造"某一天"的 rank / eligible / membership 三行数据，用于测试选股函数。"""
    calendar = pd.bdate_range("2020-01-01", periods=1)
    date = calendar[0]
    symbols = [f"S{i:02d}" for i in range(n_symbols)]
    rank_row = pd.Series(np.arange(1, n_symbols + 1, dtype="float64"), index=symbols)
    eligible_row = pd.Series(True, index=symbols)
    membership_row = pd.Series(True, index=symbols)
    return date, symbols, rank_row, eligible_row, membership_row


# ======================================================================
# 测试 1：12-1 动量公式
# ======================================================================
def test_01_relative_momentum_formula():
    """测试 1：RS250_skip20 必须等于 [Close(t-20)/Close(t-250)-1] 减去指数同期收益。

    同时验证一个最容易写错的地方：不能实现成"最近 250 日收益"。
    """
    market = make_market()
    cfg = S.StrategyConfig()
    momentum = S.calculate_relative_momentum(
        market.close, market.index_close, cfg.momentum_lookback, cfg.momentum_skip
    )

    close_values = market.close.to_numpy()
    index_values = market.index_close.to_numpy()

    for t in (250, 260, 300, 319):
        for j in (0, 7, 14):
            expected = reference_momentum(close_values[:, j], index_values, t)
            assert np.isclose(momentum.iloc[t, j], expected, rtol=1e-12, atol=1e-12)

    # 反例：如果写成了"最近 250 日收益"，第 300 行会等于下面这个值
    wrong_value = market.close.iloc[300, 0] / market.close.iloc[50, 0] - 1.0
    assert not np.isclose(momentum.iloc[300, 0], wrong_value)


def test_01b_momentum_nan_when_history_short():
    """测试 1 补充：历史不足 250 行时因子必须是 NaN。"""
    market = make_market(n_days=320)
    cfg = S.StrategyConfig()
    momentum = S.calculate_relative_momentum(
        market.close, market.index_close, cfg.momentum_lookback, cfg.momentum_skip
    )
    assert momentum.iloc[:250].isna().all().all()
    assert momentum.iloc[250:].notna().all().all()


# ======================================================================
# 测试 2：REV20 计算公式
# ======================================================================
def test_02_short_term_reversal_formula():
    """测试 2：REV20 = −(个股20日收益 − 指数20日收益)。

    必须减去指数收益，否则在熊市里会把"跟随大盘下跌"误判为"个股超跌"。
    """
    market = make_market()
    cfg = S.StrategyConfig()
    reversal = S.calculate_short_term_reversal(
        market.close, market.index_close, cfg.reversal_window
    )
    close_values = market.close.to_numpy()
    index_values = market.index_close.to_numpy()

    for t in (20, 100, 300):
        for j in (0, 5, 12):
            expected = reference_reversal(close_values[:, j], index_values, t)
            assert np.isclose(reversal.iloc[t, j], expected, rtol=1e-12, atol=1e-12)

    # 反例：不能是"个股负收益"（那样没扣指数）
    t, j = 300, 3
    stock_return = market.close.iloc[t, j] / market.close.iloc[t - 20, j] - 1.0
    assert not np.isclose(reversal.iloc[t, j], -stock_return)


# ======================================================================
# 测试 3 / 4：排名方向
# ======================================================================
def test_03_momentum_rank_direction():
    """测试 3：动量因子值越大，排名越高（排名的经济含义：1 = 最强）。"""
    calendar = pd.bdate_range("2020-01-01", periods=2)
    momentum = pd.DataFrame({"A": [0.1] * 2, "B": [0.3] * 2, "C": [0.2] * 2}, index=calendar)
    eligible = pd.DataFrame(True, index=calendar, columns=["A", "B", "C"])
    ranks = S.calculate_cross_sectional_ranks(momentum, eligible)
    date = calendar[0]
    assert ranks.loc[date, "B"] > ranks.loc[date, "C"] > ranks.loc[date, "A"]
    assert 0 < ranks.to_numpy().min() and ranks.to_numpy().max() <= 1.0


def test_04_reversal_rank_direction():
    """测试 4：反转因子值越大，排名越高（REV20 已经是相反数，所以"越弱越靠前"）。"""
    calendar = pd.bdate_range("2020-01-01", periods=2)
    reversal = pd.DataFrame({"A": [-0.1] * 2, "B": [-0.2] * 2, "C": [0.05] * 2}, index=calendar)
    eligible = pd.DataFrame(True, index=calendar, columns=["A", "B", "C"])
    ranks = S.calculate_cross_sectional_ranks(reversal, eligible)
    date = calendar[0]
    assert ranks.loc[date, "C"] > ranks.loc[date, "A"] > ranks.loc[date, "B"]


def test_04b_rank_only_within_eligible_pool():
    """测试 3/4 补充：只在当日有效池内排名，池外为 NaN。"""
    calendar = pd.bdate_range("2020-01-01", periods=1)
    momentum = pd.DataFrame({"A": [1.0], "B": [2.0], "C": [3.0]}, index=calendar)
    eligible = pd.DataFrame({"A": [True], "B": [True], "C": [False]}, index=calendar)
    ranks = S.calculate_cross_sectional_ranks(momentum, eligible)
    date = calendar[0]
    assert np.isnan(ranks.loc[date, "C"])
    assert ranks.loc[date, "B"] == 1.0
    assert ranks.loc[date, "A"] == 0.5


# ======================================================================
# 测试 5：80/20 综合评分
# ======================================================================
def test_05_composite_score_80_20():
    """测试 5：Score = 0.8 × Rank(动量) + 0.2 × Rank(反转)。"""
    calendar = pd.bdate_range("2020-01-01", periods=1)
    rank_mom = pd.DataFrame({"A": [1.0], "B": [0.5]}, index=calendar)
    rank_rev = pd.DataFrame({"A": [0.0], "B": [1.0]}, index=calendar)
    score = S.calculate_composite_score(rank_mom, rank_rev, S.StrategyConfig())
    date = calendar[0]
    assert np.isclose(score.loc[date, "A"], 0.8 * 1.0 + 0.2 * 0.0)
    assert np.isclose(score.loc[date, "B"], 0.8 * 0.5 + 0.2 * 1.0)


def test_05b_score_nan_if_component_missing():
    """测试 5 补充：任一分量缺失则评分为 NaN，绝不插补。"""
    calendar = pd.bdate_range("2020-01-01", periods=1)
    rank_mom = pd.DataFrame({"A": [1.0], "B": [np.nan]}, index=calendar)
    rank_rev = pd.DataFrame({"A": [1.0], "B": [1.0]}, index=calendar)
    score = S.calculate_composite_score(rank_mom, rank_rev, S.StrategyConfig())
    assert np.isnan(score.loc[calendar[0], "B"])


# ======================================================================
# 测试 6：前 10 买入
# ======================================================================
def test_06_top10_buy_rule():
    """测试 6：首个调仓日恰好买入 10 只，且名次为 1..10。"""
    market = make_market(symbols=[f"S{i:02d}" for i in range(15)])
    signals = S.generate_signals(market)
    first_date = signals["signal_date"].min()
    buys = signals[(signals["signal_date"] == first_date) & (signals["action"] == "BUY")]
    assert len(buys) == 10
    assert set(buys["rank"].astype(int)) == set(range(1, 11))


# ======================================================================
# 测试 7：11–30 名持仓缓冲
# ======================================================================
def test_07_hold_when_rank_between_11_and_30():
    """测试 7：已持有且排名 11–30 的股票应"继续持有"，既不卖也不重新买。"""
    date, symbols, rank_row, eligible_row, membership_row = one_day_frames()
    targets, buys, sells = S.select_target_stocks(
        date, eligible_row, rank_row, membership_row, ["S19"], S.StrategyConfig()
    )
    assert "S19" in targets
    assert all(s != "S19" for s, _ in sells)
    assert all(s != "S19" for s, _ in buys)


def test_07b_hold_means_no_trade():
    """测试 7 补充：HOLD 的 trade_weight 必须是 NaN，表示"不交易、不再平衡"。"""
    market = make_market(symbols=[f"S{i:02d}" for i in range(15)])
    signals = S.generate_signals(market)
    hold_rows = signals[signals["action"] == "HOLD"]
    assert len(hold_rows) > 0
    assert hold_rows["trade_weight"].isna().all()


# ======================================================================
# 测试 8：跌出前 30 卖出
# ======================================================================
def test_08_exit_when_rank_over_30():
    """测试 8：已持有但排名超过 30 的股票应产生卖出信号。"""
    date, symbols, rank_row, eligible_row, membership_row = one_day_frames()
    targets, buys, sells = S.select_target_stocks(
        date, eligible_row, rank_row, membership_row, ["S34"], S.StrategyConfig()
    )
    assert ("S34", S.REASON_EXIT_RANK) in sells
    assert "S34" not in targets


# ======================================================================
# 测试 9：最大持仓不超过 10
# ======================================================================
def test_09_max_positions_never_exceeded():
    """测试 9：任何调仓日的目标持仓数量都不超过 10 只。"""
    market = make_market(symbols=[f"S{i:02d}" for i in range(18)])
    signals = S.generate_signals(market)
    for date, day_rows in signals.groupby("signal_date"):
        held = day_rows[day_rows["action"].isin(["BUY", "HOLD"])]
        assert len(held) <= 10, f"{date.date()} 持有 {len(held)} 只"


# ======================================================================
# 测试 10：等权权重
# ======================================================================
def test_10_equal_weight_calculation():
    """测试 10：目标权重 = 1/N，且每个调仓日之和为 1（满仓语义）。"""
    market = make_market(symbols=[f"S{i:02d}" for i in range(15)])
    signals = S.generate_signals(market)
    for date, day_rows in signals.groupby("signal_date"):
        held = day_rows[day_rows["action"].isin(["BUY", "HOLD"])]
        assert np.allclose(held["target_weight"], 1.0 / len(held))
        assert np.isclose(held["target_weight"].sum(), 1.0)


def test_10b_weights_helper():
    """测试 10 补充：权重函数本身。"""
    cfg = S.StrategyConfig()
    weights = S.generate_target_weights(["A", "B", "C", "D"], cfg)
    assert np.isclose(sum(weights.values()), 1.0)
    assert all(np.isclose(w, 0.25) for w in weights.values())
    assert S.generate_target_weights([], cfg) == {}


def test_10c_partial_portfolio_full_mode():
    """测试 10 补充：只有 5 只时按 1/5 分配，仍然满仓。"""
    cfg = S.StrategyConfig()
    weights = S.generate_target_weights(["A", "B", "C", "D", "E"], cfg)
    assert all(np.isclose(w, 0.2) for w in weights.values())


def test_10d_slot_mode_retains_cash():
    """测试 10 补充：equal_slot 模式下不足 10 只在信号层就留现金。"""
    cfg = S.StrategyConfig(weight_mode="equal_slot")
    weights = S.generate_target_weights(["A", "B", "C"], cfg)
    assert np.isclose(sum(weights.values()), 3.0 / 10.0)


# ======================================================================
# 测试 11：BUY / HOLD / SELL 的 trade_weight
# ======================================================================
def test_11_trade_weight_semantics():
    """测试 11：BUY 的 trade_weight 等于目标权重；HOLD 为 NaN；SELL 为 0。

    注意股票池必须大于 top_n_hold(30)，否则任何持仓都排在 30 名以内、
    永远不会因排名跌出而卖出（那正是缓冲机制的设计）。
    """
    market = make_market(style="rotating", symbols=[f"S{i:02d}" for i in range(40)])
    signals = S.generate_signals(market)

    buy_rows = signals[signals["action"] == "BUY"]
    hold_rows = signals[signals["action"] == "HOLD"]
    sell_rows = signals[signals["action"] == "SELL"]

    assert len(buy_rows) > 0 and len(hold_rows) > 0
    assert len(sell_rows) > 0, "40 只股票轮动应产生卖出"
    assert np.allclose(buy_rows["trade_weight"], buy_rows["target_weight"])
    assert hold_rows["trade_weight"].isna().all()
    assert (sell_rows["trade_weight"] == 0.0).all()
    assert (sell_rows["target_weight"] == 0.0).all()


# ======================================================================
# 测试 12：membership 缺失值报错
# ======================================================================
def test_12_membership_nan_raises():
    """测试 12：成分股矩阵含 NaN 必须报错。

    背景：pandas 里 np.nan 转 bool 会变成 True，
    如果不拦住，就会把"未知成分股状态"当成"是成分股"。
    """
    market = make_market()
    bad_membership = market.membership.astype(float).copy()
    bad_membership.iloc[0, 0] = np.nan
    bad_market = S.MarketData(close=market.close, index_close=market.index_close,
                              membership=bad_membership, calendar=market.calendar)
    with pytest.raises(ValueError, match="缺失值"):
        S.validate_input_data(bad_market)


def test_12b_membership_illegal_values_raise():
    """测试 12 补充：成分股出现 0/1 以外的数值或字符串都要报错。"""
    market = make_market()

    bad_values = market.membership.astype(object).copy()
    bad_values.iloc[0, 0] = 2
    with pytest.raises(ValueError):
        S.validate_input_data(S.MarketData(
            close=market.close, index_close=market.index_close,
            membership=bad_values, calendar=market.calendar))

    bad_string = market.membership.astype(object).copy()
    bad_string.iloc[0, 0] = "1"
    with pytest.raises(ValueError):
        S.validate_input_data(S.MarketData(
            close=market.close, index_close=market.index_close,
            membership=bad_string, calendar=market.calendar))


def test_12c_snapshot_expansion_is_asof():
    """测试 12 补充：快照必须按 as-of 展开，不能用未来快照补历史。"""
    calendar = pd.bdate_range("2021-01-01", periods=8)
    snapshots = pd.DataFrame({
        "date": [calendar[0], calendar[3], calendar[3]],
        "symbol": ["A", "A", "B"],
    })
    membership = S.build_membership_from_snapshots(snapshots, calendar)
    assert membership.loc[calendar[0], "A"]
    assert not membership.loc[calendar[0], "B"], "B 在 1/1 不该出现（用了未来信息）"
    assert not membership.loc[calendar[2], "B"]
    assert membership.loc[calendar[3], "B"]


def test_12d_snapshot_columns_alignment():
    """测试 12 补充：传入 columns 时，输出列必须与行情列完全一致。"""
    calendar = pd.bdate_range("2021-01-01", periods=5)
    snapshots = pd.DataFrame({
        "date": [calendar[0], calendar[0]],
        "symbol": ["A", "B"],
    })
    aligned = S.build_membership_from_snapshots(snapshots, calendar,
                                                columns=["B", "A", "C"])
    assert list(aligned.columns) == ["B", "A", "C"]
    assert aligned["B"].all() and aligned["A"].all()
    assert not aligned["C"].any(), "从未出现在快照中的股票应填 False"


def test_12e_snapshot_code_format_mismatch_raises():
    """测试 12 补充：快照代码与目标列格式完全对不上时，必须报错提示。"""
    calendar = pd.bdate_range("2021-01-01", periods=5)
    snapshots = pd.DataFrame({"date": [calendar[0]], "symbol": ["000001"]})
    with pytest.raises(ValueError, match="代码"):
        S.build_membership_from_snapshots(snapshots, calendar,
                                          columns=["000001.SZ", "600000.SH"])


# ======================================================================
# 测试 13：整数股票代码
# ======================================================================
def test_13_integer_symbols():
    """测试 13：close 的列是整数代码时，排名与输出都要正确。"""
    n_days = 320
    calendar = pd.bdate_range("2020-01-01", periods=n_days)
    symbols = list(range(601, 613))          # 整数代码
    data = {s: 100.0 * (1.0 + 0.0005 * (i + 1)) ** np.arange(n_days)
            for i, s in enumerate(symbols)}
    close = pd.DataFrame(data, index=calendar)
    index_close = pd.Series(1000.0 * 1.0002 ** np.arange(n_days), index=calendar)
    membership = pd.DataFrame(True, index=calendar, columns=symbols)
    market = S.MarketData(close=close, index_close=index_close,
                          membership=membership, calendar=calendar)

    rank_matrix = S.prepare_factors(market)["rank"]
    last_day = calendar[-1]
    assert rank_matrix.loc[last_day, 612] == 1.0, "涨得最快的整数代码应排第 1"
    assert rank_matrix.loc[last_day, 601] == 12.0, "涨得最慢的应排最后"

    signals = S.generate_signals(market)
    assert isinstance(signals["symbol"].iloc[0], (int, np.integer))


# ======================================================================
# 测试 14：字符串股票代码
# ======================================================================
def test_14_string_symbols_with_suffix():
    """测试 14：兼容 000001.SZ / 600000.SH 这类字符串代码。"""
    symbols = ["000001.SZ", "600000.SH", "300750.SZ", "688981.SH", "002450.SZ"]
    market = make_market(symbols=symbols)
    signals = S.generate_signals(market)
    assert set(signals["symbol"].unique()).issubset(set(symbols))


# ======================================================================
# 测试 15：历史数据不足
# ======================================================================
def test_15_insufficient_history_raises():
    """测试 15：总行数不足 251 时必须报错，不能静默产出全 NaN 因子。"""
    market = make_market(n_days=200)
    with pytest.raises(ValueError, match="不足以计算"):
        S.generate_signals(market)


def test_15b_min_history_off_by_one():
    """测试 15 补充：min_history 小于 lookback+1 时构造即报错。"""
    with pytest.raises(ValueError):
        S.StrategyConfig(min_history=250, momentum_lookback=250)


def test_15c_no_signal_before_eligible():
    """测试 15 补充：首个信号不得早于因子可算的那一天。"""
    market = make_market(n_days=320)
    signals = S.generate_signals(market)
    assert signals["signal_date"].min() >= market.calendar[250]


# ======================================================================
# 测试 16：调仓锚点一致性
# ======================================================================
def test_16_rebalance_anchor_stable_across_windows():
    """测试 16：调仓锚点由完整历史决定，start/end 只截取，不重算。

    这是 P0 级要求：若锚点随 start 变化，全样本回测与分段回测的调仓日会错开，
    分段结果无法与整体对应，样本外测试也失去意义。
    """
    market = make_market(n_days=400)
    eligible = S.prepare_factors(market)["eligible"]
    full_dates = S.get_rebalance_dates(market.calendar, eligible)

    for start, end in [
        (market.calendar[300], None),
        (market.calendar[320], market.calendar[380]),
        (None, market.calendar[350]),
        (market.calendar[260], market.calendar[300]),
    ]:
        subset = S.get_rebalance_dates(market.calendar, eligible, start=start, end=end)
        expected = [d for d in full_dates
                    if (start is None or d >= start) and (end is None or d <= end)]
        assert subset == expected


def test_16b_rebalance_every_20_trading_days():
    """测试 16 补充：相邻调仓日必须相隔 20 个交易日。"""
    market = make_market(n_days=340)
    signals = S.generate_signals(market)
    dates = list(signals["signal_date"].unique())
    positions = [market.calendar.get_loc(d) for d in dates]
    gaps = [positions[i + 1] - positions[i] for i in range(len(positions) - 1)]
    assert gaps and all(g == 20 for g in gaps)


def test_16c_rebalance_dates_reject_misaligned_index():
    """测试 16 补充：eligible 索引与 calendar 不一致时必须报错（不静默算错）。"""
    market = make_market(n_days=320)
    eligible = S.prepare_factors(market)["eligible"]
    bad = eligible.iloc[:-5]
    with pytest.raises(ValueError, match="eligible.index"):
        S.get_rebalance_dates(market.calendar, bad)


# ======================================================================
# 测试 17：实际持仓模式
# ======================================================================
def test_17_actual_holdings_mode():
    """测试 17：传入实际持仓后，策略以外部持仓为准。

    构造：所有调仓日都反馈"空持仓"
          → 策略每次都必须全额新开仓，一行 HOLD 都不该出现。
    """
    market = make_market(n_days=340, symbols=[f"S{i:02d}" for i in range(15)])
    baseline = S.generate_signals(market)
    dates = sorted(baseline["signal_date"].unique())

    empty_holdings = {d: set() for d in dates}
    signals = S.generate_signals(market, holdings_by_date=empty_holdings)

    assert len(signals[signals["action"] == "HOLD"]) == 0, "外部反馈空持仓时不应出现 HOLD"
    assert len(signals[signals["action"] == "BUY"]) > 0


def test_17b_holdings_missing_dates_raises():
    """测试 17 补充：实际持仓没有覆盖所有调仓日时必须报错。"""
    market = make_market(n_days=340, symbols=[f"S{i:02d}" for i in range(15)])
    signals = S.generate_signals(market)
    dates = sorted(signals["signal_date"].unique())
    with pytest.raises(ValueError, match="每一个调仓日"):
        S.generate_signals(market, holdings_by_date={dates[0]: set()})


# ======================================================================
# 测试 18：空字典持仓输入（P0-1）
# ======================================================================
def test_18_empty_dict_triggers_error():
    """测试 18：传入空字典 {} 必须报错，而不是静默退回"假设成交"的信号模式。

    背景（P0-1）：
        旧代码写的是 `if holdings_by_date:`，空字典是 falsy，
        于是整段实际持仓逻辑被跳过，策略假装所有委托都成交了。
        现在改成 `is not None`，空字典会走到覆盖度检查并报错。
    """
    market = make_market(n_days=340, symbols=[f"S{i:02d}" for i in range(15)])
    with pytest.raises(ValueError, match="每一个调仓日"):
        S.generate_signals(market, holdings_by_date={})


def test_18b_none_means_simulation_mode():
    """测试 18 补充：不传（None）才是"信号模式"，这是正常的两段式用法。"""
    market = make_market(n_days=340, symbols=[f"S{i:02d}" for i in range(15)])
    signals = S.generate_signals(market, holdings_by_date=None)
    assert len(signals) > 0
    assert set(signals["action"]).issubset({"BUY", "HOLD", "SELL"})


# ======================================================================
# 测试 19：未知持仓
# ======================================================================
def test_19_unknown_holding_raises():
    """测试 19：持仓中出现行情矩阵里没有的股票，默认必须报错。"""
    market = make_market(n_days=340, symbols=[f"S{i:02d}" for i in range(15)])
    with pytest.raises(ValueError, match="未知股票"):
        S.generate_signals(market, initial_holdings={"GHOST"})


def test_19b_unknown_holding_can_be_dropped():
    """测试 19 补充：显式设置 drop 时可以剔除未知持仓并告警。"""
    market = make_market(n_days=340, symbols=[f"S{i:02d}" for i in range(15)])
    signals = S.generate_signals(market)
    dates = sorted(signals["signal_date"].unique())
    with pytest.warns(RuntimeWarning):
        result = S.generate_signals(
            market,
            config=S.StrategyConfig(on_unknown_holdings="drop"),
            holdings_by_date={d: {"GHOST"} for d in dates},
        )
    assert "GHOST" not in set(result["symbol"].astype(str))


# ======================================================================
# 测试 20：停牌股票处理
# ======================================================================
def test_20_suspended_not_sold():
    """测试 20：已持仓股票当天算不出排名（停牌）时，必须保留，不能标记卖出。"""
    calendar = pd.bdate_range("2020-01-01", periods=1)
    date = calendar[0]
    symbols = ["S0", "S1"]
    rank_row = pd.Series([1.0, np.nan], index=symbols)
    eligible_row = pd.Series([True, False], index=symbols)
    membership_row = pd.Series([True, True], index=symbols)

    targets, buys, sells = S.select_target_stocks(
        date, eligible_row, rank_row, membership_row, ["S0", "S1"], S.StrategyConfig()
    )
    assert "S1" in targets
    assert all(s != "S1" for s, _ in sells)


def test_20b_suspended_end_to_end():
    """测试 20 补充：完整流程中，停牌股应输出 HOLD + hold_not_evaluable。"""
    market = make_market(symbols=[f"S{i:02d}" for i in range(15)])
    signals = S.generate_signals(market)
    dates = sorted(signals["signal_date"].unique())
    first_date, second_date = dates[0], dates[1]

    holdings = signals[(signals["signal_date"] == first_date)
                       & (signals["action"] == "BUY")]["symbol"].tolist()
    victim = holdings[0]

    close = market.close.copy()
    close.loc[second_date:, victim] = np.nan        # 从第二个调仓日起停牌
    market2 = S.MarketData(close=close, index_close=market.index_close,
                           membership=market.membership, calendar=market.calendar)

    result = S.generate_signals(market2, initial_holdings=holdings)
    row = result[(result["signal_date"] == second_date) & (result["symbol"] == victim)]
    assert len(row) == 1
    assert row.iloc[0]["action"] == "HOLD"
    assert row.iloc[0]["reason"] == S.REASON_HOLD_NOT_EVALUABLE
    assert pd.isna(row.iloc[0]["trade_weight"])


def test_20c_removed_from_index_exit():
    """测试 20 补充：持仓股被调出沪深300 时，产生退出信号。"""
    calendar = pd.bdate_range("2020-01-01", periods=1)
    date = calendar[0]
    symbols = ["S0", "S1"]
    rank_row = pd.Series([1.0, 2.0], index=symbols)
    eligible_row = pd.Series([True, True], index=symbols)
    membership_row = pd.Series([True, False], index=symbols)

    targets, buys, sells = S.select_target_stocks(
        date, eligible_row, rank_row, membership_row, ["S1"], S.StrategyConfig()
    )
    assert ("S1", S.REASON_EXIT_INDEX) in sells


# ======================================================================
# 测试 21：并列排名稳定性
# ======================================================================
def test_21_ties_deterministic():
    """测试 21：评分相同时，按股票代码字符串升序稳定排序，结果可重现。"""
    calendar = pd.bdate_range("2020-01-01", periods=1)
    date = calendar[0]
    symbols = ["S05", "S01", "S03", "S02"]
    rank_row = pd.Series([1.0, 1.0, 2.0, 2.0], index=symbols)
    eligible_row = pd.Series(True, index=symbols)
    membership_row = pd.Series(True, index=symbols)

    first = S.select_target_stocks(date, eligible_row, rank_row, membership_row,
                                   [], S.StrategyConfig())
    second = S.select_target_stocks(date, eligible_row, rank_row, membership_row,
                                    [], S.StrategyConfig())
    assert first[0] == second[0] == ["S01", "S05", "S02", "S03"]


def test_21b_repeat_runs_identical():
    """测试 21 补充：同一输入连续两次运行，输出逐行完全一致。"""
    market = make_market()
    pd.testing.assert_frame_equal(S.generate_signals(market),
                                  S.generate_signals(market))


# ======================================================================
# 测试 22：未来函数检查
# ======================================================================
def test_22_no_lookahead_by_truncation():
    """测试 22：把数据截断到 T 日，T 日及之前的信号必须逐行完全一致。

    这是排除未来函数最有力的检验：只要用到了任何未来信息，
    截断后早期信号一定会变化。
    """
    market = make_market(n_days=320)
    full = S.generate_signals(market)

    cut_row = 300
    cut_date = market.calendar[cut_row]
    truncated_market = S.MarketData(
        close=market.close.iloc[: cut_row + 1],
        index_close=market.index_close.iloc[: cut_row + 1],
        membership=market.membership.iloc[: cut_row + 1],
        calendar=market.calendar[: cut_row + 1],
    )
    truncated = S.generate_signals(truncated_market)

    before_full = full[full["signal_date"] <= cut_date].reset_index(drop=True)
    before_trunc = truncated[truncated["signal_date"] <= cut_date].reset_index(drop=True)
    assert len(before_full) == len(before_trunc) > 0
    pd.testing.assert_frame_equal(before_full, before_trunc, check_dtype=False)


def test_22b_future_price_change_no_effect():
    """测试 22 补充：篡改最后一天的价格，不改变此前任何信号。"""
    market = make_market(n_days=320)
    original = S.generate_signals(market)

    modified_close = market.close.copy()
    modified_close.iloc[-1] = modified_close.iloc[-1] * 1.8
    modified_market = S.MarketData(close=modified_close,
                                   index_close=market.index_close,
                                   membership=market.membership,
                                   calendar=market.calendar)
    modified = S.generate_signals(modified_market)

    last_date = original["signal_date"].max()
    a = original[original["signal_date"] < last_date].reset_index(drop=True)
    b = modified[modified["signal_date"] < last_date].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b, check_dtype=False)


# ======================================================================
# 测试 23：市场广度计算
# ======================================================================
def test_23_breadth_denominator_excludes_invalid_ma():
    """测试 23：广度分母必须排除"MA20 还算不出来"的股票。

    构造：A 全程有数据且上涨（收盘 > MA20）；
          B 第 26 天才开始有数据（MA20 在观测日仍是 NaN）。
    正确实现：分母只有 A → 广度 = 1/1 = 1.0。
    错误实现：分母算上 A 和 B，B 又被判为"在均线下方" → 广度 = 1/2 = 0.5。
    """
    n_days = 40
    calendar = pd.bdate_range("2021-01-01", periods=n_days)
    close = pd.DataFrame(index=calendar, columns=["A", "B"], dtype=float)
    close["A"] = 100.0 * 1.001 ** np.arange(n_days)
    close["B"] = np.nan
    close.loc[calendar[25]:, "B"] = 50.0

    index_close = pd.Series(1000.0 * 1.0002 ** np.arange(n_days), index=calendar)
    membership = pd.DataFrame(True, index=calendar, columns=["A", "B"])
    market = S.MarketData(close=close, index_close=index_close,
                          membership=membership, calendar=calendar)

    breadth = S.MarketBreadthOverlay(ma_window=20).compute_breadth(market)
    assert np.isclose(breadth.loc[calendar[-1]], 1.0)


def test_23b_breadth_does_not_affect_main_strategy():
    """测试 23 补充：广度模块是独立的，不能影响主策略输出。"""
    market = make_market(n_days=340)
    baseline = S.generate_signals(market)
    _ = S.MarketBreadthOverlay().compute_breadth(market)
    pd.testing.assert_frame_equal(baseline, S.generate_signals(market))


def test_23c_breadth_flag_raises():
    """测试 23 补充：主策略未接入广度，打开开关必须显式报错而不是静默无效。"""
    market = make_market(n_days=320)
    with pytest.raises(NotImplementedError):
        S.generate_signals(market, S.StrategyConfig(enable_breadth_overlay=True))


# ======================================================================
# 本轮 P0 专项测试
# ======================================================================
def test_p0_2_signal_order_sell_first():
    """P0-2：同一调仓日内，信号顺序必须是 SELL → BUY → HOLD。

    旧版按 action 字符串排序，字典序是 BUY < HOLD < SELL，SELL 被排到最后，
    与接口文档"先卖后买"相反。

    股票池用 40 只：必须大于 top_n_hold(30)，否则排名轮换也不会触发卖出。
    """
    market = make_market(style="rotating", symbols=[f"S{i:02d}" for i in range(40)])
    signals = S.generate_signals(market)

    multi_action_days = 0
    days_with_sell_and_buy = 0
    for date, day_rows in signals.groupby("signal_date"):
        order = list(dict.fromkeys(day_rows["action"]))
        if len(order) <= 1:
            continue
        multi_action_days += 1
        # 用优先级检查，而不是硬编码列表：允许某一天只有其中两种动作
        priorities = [S.ACTION_PRIORITY[a] for a in order]
        assert priorities == sorted(priorities), \
            f"{date.date()} 的动作顺序 {order} 不符合 SELL→BUY→HOLD"
        if "SELL" in order and "BUY" in order:
            days_with_sell_and_buy += 1
            assert order.index("SELL") < order.index("BUY"), \
                f"{date.date()} 的 SELL 没有排在 BUY 前面"

    assert multi_action_days > 0, "测试数据没有产生「同一天多种动作」的场景"
    assert days_with_sell_and_buy > 0, "测试数据没有产生「同一天既卖又买」的关键场景"


def test_p0_3_official_params_enforced():
    """P0-3：偏离正式参数必须报错，除非显式使用 experimental 工厂方法。"""
    # 正式配置
    assert S.StrategyConfig().is_official
    assert S.StrategyConfig.official().is_official

    # 偏离正式参数 → 报错
    with pytest.raises(ValueError, match="偏离正式策略配置"):
        S.StrategyConfig(score_weight_momentum=0.9, score_weight_reversal=0.1)
    with pytest.raises(ValueError, match="偏离正式策略配置"):
        S.StrategyConfig(top_n_buy=8)

    # 显式实验入口 → 允许
    experimental = S.StrategyConfig.experimental(
        score_weight_momentum=0.9, score_weight_reversal=0.1)
    assert not experimental.is_official
    assert "score_weight_momentum" in experimental.deviations_from_official

    # 非核心参数（权重模式、未知持仓策略）不需要实验开关
    assert S.StrategyConfig(weight_mode="equal_slot").is_official
    assert S.StrategyConfig(on_unknown_holdings="drop").is_official


def test_p0_3b_experimental_run_warns():
    """P0-3 补充：用实验参数跑信号时，必须发出 RuntimeWarning。"""
    market = make_market(n_days=320)
    experimental = S.StrategyConfig.experimental(
        score_weight_momentum=0.9, score_weight_reversal=0.1)
    with pytest.warns(RuntimeWarning, match="不是正式策略参数"):
        S.generate_signals(market, experimental)


def test_p1_start_after_end_raises():
    """P1：start 晚于 end 时必须报错，不能静默返回空表。"""
    market = make_market(n_days=340)
    with pytest.raises(ValueError, match="不能晚于"):
        S.generate_signals(market, start=market.calendar[330], end=market.calendar[300])


def test_p1_factors_can_be_reused():
    """P1：传入已算好的因子面板，结果必须与内部重算完全一致。"""
    market = make_market(n_days=340)
    factors = S.prepare_factors(market)
    reused = S.generate_signals(market, factors=factors)
    recomputed = S.generate_signals(market)
    pd.testing.assert_frame_equal(reused, recomputed)


def test_p1_factors_missing_keys_raises():
    """P1 补充：传入残缺的因子面板必须报错。"""
    market = make_market(n_days=340)
    with pytest.raises(ValueError, match="缺少必要的键"):
        S.generate_signals(market, factors={"eligible": None})


def test_p1_holdings_extra_dates_warn():
    """P1：holdings_by_date 里有多余日期时，应告警说明这些记录不生效。"""
    market = make_market(n_days=340, symbols=[f"S{i:02d}" for i in range(15)])
    signals = S.generate_signals(market)
    dates = sorted(signals["signal_date"].unique())
    full_map = {d: set() for d in dates}
    full_map[pd.Timestamp("2019-01-04")] = {"S00"}    # 一个非调仓日

    with pytest.warns(RuntimeWarning, match="不是本次的调仓日"):
        S.generate_signals(market, holdings_by_date=full_map)


def test_extra_input_validation():
    """额外：一批输入校验项。"""
    market = make_market()

    # 缺成分股矩阵
    with pytest.raises((ValueError, TypeError)):
        S.validate_input_data(S.MarketData(
            close=market.close, index_close=market.index_close,
            membership=None, calendar=market.calendar))

    # 日历不对齐
    with pytest.raises(ValueError):
        S.validate_input_data(S.MarketData(
            close=market.close, index_close=market.index_close,
            membership=market.membership, calendar=market.calendar[:-5]))

    # 指数缺失
    bad_index = market.index_close.copy()
    bad_index.iloc[10] = np.nan
    with pytest.raises(ValueError):
        S.validate_input_data(S.MarketData(
            close=market.close, index_close=bad_index,
            membership=market.membership, calendar=market.calendar))

    # 非正价格
    bad_close = market.close.copy()
    bad_close.iloc[5, 2] = 0.0
    with pytest.raises(ValueError, match="非正数"):
        S.validate_input_data(S.MarketData(
            close=bad_close, index_close=market.index_close,
            membership=market.membership, calendar=market.calendar))

    # 带时区的日历
    with pytest.raises(ValueError, match="时区"):
        S.validate_input_data(S.MarketData(
            close=market.close, index_close=market.index_close,
            membership=market.membership,
            calendar=market.calendar.tz_localize("Asia/Shanghai")))


def test_extra_signal_schema():
    """额外：输出列名与 SIGNAL_COLUMNS 完全一致，且无重复 (日期, 代码)。"""
    market = make_market(style="rotating", symbols=[f"S{i:02d}" for i in range(15)])
    signals = S.generate_signals(market)
    assert list(signals.columns) == S.SIGNAL_COLUMNS
    assert signals.duplicated(["signal_date", "symbol"]).sum() == 0
    assert not [c for c in signals.columns if c.startswith("_")]
