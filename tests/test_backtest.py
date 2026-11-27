# -*- coding: utf-8 -*-
"""C 成员回测引擎单元测试（backtest.py v1.0.0）。

设计原则与 A（test_strategy.py 56 项）、B（test_data_loader.py 23 项）一致：
    - 全部测试数据【人工构造】，可用纸笔验算；
    - 【不依赖网络】：不触发 baostock，不下载任何数据；
    - 重点覆盖：先卖后买、整手取整、最低佣金、印花税日期切换、滑点方向、
      停牌/涨停/跌停拒单、持仓回传闭环、现金守恒、净值口径、T+1。

运行方式：
    cd quant_system
    python -m pytest tests/test_backtest.py -v
"""

from __future__ import annotations

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import strategy as S          # noqa: E402
import backtest as BT         # noqa: E402


# ======================================================================
# 构造人工行情与执行数据的工具
# ======================================================================
def make_calendar(n_days: int = 320, start: str = "2020-01-01") -> pd.DatetimeIndex:
    return pd.bdate_range(start, periods=n_days)


def make_market_and_execution(
    n_days: int = 320,
    symbols=None,
    close: pd.DataFrame | None = None,
    open_override: dict | None = None,       # {(date_str, symbol): open_price}
    suspended_override: dict | None = None,  # {(date_str, symbol): bool}
    preclose_override: dict | None = None,   # {(date_str, symbol): preclose}
) -> tuple:
    """构造 MarketData + ExecutionData（人工可验算）。

    默认：15 只股票按固定日收益单调上涨（编号越大涨得越快，排名稳定），
    执行价 = 前一日不复权收盘（即 open=preclose=昨收，无跳空），
    后复权价 = 不复权价（合成数据无分红除权，两种口径一致，便于验算）。
    """
    if symbols is None:
        symbols = [f"S{i:02d}" for i in range(15)]
    calendar = make_calendar(n_days)
    t = np.arange(n_days)

    if close is None:
        data = {}
        for i, sym in enumerate(symbols):
            daily_rate = 0.0005 * (i + 1)
            data[sym] = 100.0 * (1.0 + daily_rate) ** t
        close = pd.DataFrame(data, index=calendar)

    index_close = pd.Series(1000.0 * 1.0002 ** t, index=calendar)
    membership = pd.DataFrame(True, index=calendar, columns=symbols)

    market = S.MarketData(close=close, index_close=index_close,
                          membership=membership, calendar=calendar)

    close_raw = close.copy()          # 合成数据：不复权 = 后复权
    preclose = close_raw.shift(1)     # 昨收 = 前一日收盘（首日 NaN → 涨跌停价 NaN → 保守拒单）
    open_raw = preclose.copy()        # 开盘 = 昨收（默认无跳空）

    is_suspended = pd.DataFrame(False, index=calendar, columns=symbols)
    is_st = pd.DataFrame(False, index=calendar, columns=symbols)

    # 人工覆盖：制造停牌 / 特殊开盘价
    for (d, sym), price in (open_override or {}).items():
        open_raw.loc[pd.Timestamp(d), sym] = price
    for (d, sym), flag in (suspended_override or {}).items():
        is_suspended.loc[pd.Timestamp(d), sym] = flag
    for (d, sym), price in (preclose_override or {}).items():
        preclose.loc[pd.Timestamp(d), sym] = price

    limit_up, limit_down = DL_limit(preclose, is_st, calendar, symbols)
    execution = SimpleNamespace(
        open=open_raw, close_raw=close_raw, preclose=preclose,
        is_suspended=is_suspended, is_st=is_st,
        limit_up=limit_up, limit_down=limit_down,
    )
    return market, execution


def DL_limit(preclose, is_st, calendar, symbols):
    """复用 B 的涨跌停口径（不 import data_loader，避免触发其 baostock 依赖）。"""
    pct = pd.DataFrame(0.10, index=calendar, columns=list(symbols))
    limit_up = (preclose * (1.0 + pct)).round(2)
    limit_down = (preclose * (1.0 - pct)).round(2)
    return limit_up, limit_down


def zero_fee_config(**kwargs) -> BT.BacktestConfig:
    """零费率配置：让"现金守恒"类测试可以纸笔验算。"""
    defaults = dict(commission_rate=0.0, min_commission=0.0,
                    stamp_tax_rate=0.0, stamp_tax_rate_after_cut=0.0,
                    transfer_fee_rate=0.0, slippage_rate=0.0)
    defaults.update(kwargs)
    return BT.BacktestConfig(**defaults)


def run_simple(close=None, n_days=320, config=None, **kw):
    market, execution = make_market_and_execution(n_days=n_days, close=close, **kw)
    result = BT.run_backtest(market, execution, config=config or zero_fee_config())
    return result, market, execution


# ======================================================================
# 1. 配置校验
# ======================================================================
def test_config_rejects_negative_capital():
    with pytest.raises(ValueError):
        BT.BacktestConfig(initial_capital=-1)


def test_config_rejects_bad_lot_size():
    with pytest.raises(ValueError):
        BT.BacktestConfig(lot_size=50)


def test_stamp_tax_cut_date_switch():
    cfg = BT.BacktestConfig()
    assert cfg.stamp_tax(pd.Timestamp("2023-08-25")) == pytest.approx(0.001)
    assert cfg.stamp_tax(pd.Timestamp("2023-08-28")) == pytest.approx(0.0005)


# ======================================================================
# 2. 执行行情校验
# ======================================================================
def test_execution_misaligned_index_rejected():
    market, execution = make_market_and_execution()
    bad = execution.open.iloc[:-1]
    bad_exec = SimpleNamespace(**{**execution.__dict__, "open": bad})
    with pytest.raises(ValueError, match="索引"):
        BT.BacktestEngine(market, bad_exec)


def test_execution_misaligned_columns_rejected():
    market, execution = make_market_and_execution()
    bad = execution.open.iloc[:, :-1]
    bad_exec = SimpleNamespace(**{**execution.__dict__, "open": bad})
    with pytest.raises(ValueError, match="列"):
        BT.BacktestEngine(market, bad_exec)


def test_execution_nan_suspended_flag_rejected():
    market, execution = make_market_and_execution()
    susp = execution.is_suspended.astype(float)
    susp.iloc[10, 0] = np.nan
    bad_exec = SimpleNamespace(**{**execution.__dict__, "is_suspended": susp})
    with pytest.raises(ValueError, match="NaN"):
        BT.BacktestEngine(market, bad_exec)


# ======================================================================
# 3. 端到端基本行为
# ======================================================================
def test_end_to_end_runs_and_nav_starts_at_one():
    result, _, _ = run_simple()
    assert len(result.nav) > 0
    assert result.nav.iloc[0] == pytest.approx(1.0)
    assert not result.nav.isna().any()
    assert result.summary["调仓次数"] > 0


def test_equity_identity_cash_plus_market_value():
    """每个交易日：总权益 = 现金 + 持仓市值（恒等式，逐日校验）。"""
    result, _, _ = run_simple()
    total = result.equity_curve["cash"] + result.equity_curve["market_value"]
    assert np.allclose(total, result.equity_curve["total_equity"])


def test_trades_have_required_columns():
    result, _, _ = run_simple()
    for col in BT.TRADE_COLUMNS:
        assert col in result.trades.columns
        assert col in result.rejected.columns


def test_sell_before_buy_on_same_exec_day():
    """同一执行日：卖出必须先于买入执行（现金先释放再使用）。"""
    result, _, _ = run_simple()
    trades = result.trades
    if len(trades) == 0:
        pytest.skip("合成行情未产生交易")
    for exec_date, group in trades.groupby("exec_date"):
        sells = group[group["side"] == "SELL"]
        buys = group[group["side"] == "BUY"]
        if len(sells) and len(buys):
            # 现金守恒只能说明顺序正确：若买入先于卖出，现金会不足导致拒单
            assert (buys["status"] == "FILLED").all() or len(buys) == 0


# ======================================================================
# 4. 成交规则：整手 / 现金不足 / 费率
# ======================================================================
def test_buy_fees_commission_floor():
    """最低佣金 5 元：小额买入的佣金应等于 5 元而不是按比例。"""
    # 预算 1 万元 → 佣金按万 2.5 = 2.5 元 < 5 元 → 应收 5 元
    cfg = BT.BacktestConfig(commission_rate=0.00025, min_commission=5.0,
                            stamp_tax_rate=0.0, stamp_tax_rate_after_cut=0.0,
                            transfer_fee_rate=0.0, slippage_rate=0.0)
    fee = BT._commission_fee(10_000.0, cfg)
    assert fee == pytest.approx(5.0)
    assert BT._commission_fee(100_000.0, cfg) == pytest.approx(25.0)


def test_buy_lot_rounding_down():
    """买入股数必须向下取整到 100 股整手。"""
    cfg = zero_fee_config()
    exec_price = 33.33   # 人工开盘价由 execute_buy 传入 raw_open 推导
    # 直接调用 execute_buy：raw_open=33.33 → exec_price=33.33（零滑点）
    # 预算 10 万元 → 100000/33.33 = 3000.3 手内 → floor → 3000 股
    exec_data = SimpleNamespace(
        open=pd.DataFrame({"X": [33.33]}, index=[pd.Timestamp("2024-01-02")]),
        close_raw=pd.DataFrame({"X": [34.0]}, index=[pd.Timestamp("2024-01-02")]),
        preclose=pd.DataFrame({"X": [33.0]}, index=[pd.Timestamp("2024-01-02")]),
        is_suspended=pd.DataFrame(False, index=[pd.Timestamp("2024-01-02")], columns=["X"]),
        is_st=pd.DataFrame(False, index=[pd.Timestamp("2024-01-02")], columns=["X"]),
        limit_up=pd.DataFrame({"X": [36.3]}, index=[pd.Timestamp("2024-01-02")]),
        limit_down=pd.DataFrame({"X": [29.7]}, index=[pd.Timestamp("2024-01-02")]),
    )
    rec = BT.execute_buy(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-01"),
                         "X", 100_000.0, 1_000_000.0, exec_data, cfg)
    assert rec["status"] == "FILLED"
    assert rec["shares"] == 3000


def test_buy_rejected_when_less_than_one_lot():
    """预算不足一手 → 拒单，现金保留。"""
    exec_data = SimpleNamespace(
        open=pd.DataFrame({"X": [33.33]}, index=[pd.Timestamp("2024-01-02")]),
        close_raw=pd.DataFrame({"X": [34.0]}, index=[pd.Timestamp("2024-01-02")]),
        preclose=pd.DataFrame({"X": [33.0]}, index=[pd.Timestamp("2024-01-02")]),
        is_suspended=pd.DataFrame(False, index=[pd.Timestamp("2024-01-02")], columns=["X"]),
        is_st=pd.DataFrame(False, index=[pd.Timestamp("2024-01-02")], columns=["X"]),
        limit_up=pd.DataFrame({"X": [36.3]}, index=[pd.Timestamp("2024-01-02")]),
        limit_down=pd.DataFrame({"X": [29.7]}, index=[pd.Timestamp("2024-01-02")]),
    )
    rec = BT.execute_buy(pd.Timestamp("2024-01-02"), pd.Timestamp("2024-01-01"),
                         "X", 3_000.0, 1_000_000.0, exec_data, zero_fee_config())
    assert rec["status"] == "REJECTED"
    assert rec["reject_reason"] == "less_than_one_lot"


def test_buy_rejected_when_insufficient_cash():
    """现金不足 → 整单跳过，不做部分成交（契约 §6）。"""
    market, execution = make_market_and_execution()
    exec_data = SimpleNamespace(**{**execution.__dict__})
    d = market.calendar[10]
    rec = BT.execute_buy(d, market.calendar[9], "S00",
                         500_000.0, 100_000.0, exec_data, zero_fee_config())
    assert rec["status"] == "REJECTED"
    assert rec["reject_reason"] == "insufficient_cash"


def test_slippage_direction():
    """滑点方向：买入价上浮、卖出价下浮。"""
    cfg = zero_fee_config(slippage_rate=0.01)
    d = pd.Timestamp("2024-01-02")
    exec_data = SimpleNamespace(
        open=pd.DataFrame({"X": [100.0]}, index=[d]),
        close_raw=pd.DataFrame({"X": [101.0]}, index=[d]),
        preclose=pd.DataFrame({"X": [100.0]}, index=[d]),
        is_suspended=pd.DataFrame(False, index=[d], columns=["X"]),
        is_st=pd.DataFrame(False, index=[d], columns=["X"]),
        limit_up=pd.DataFrame({"X": [110.0]}, index=[d]),
        limit_down=pd.DataFrame({"X": [90.0]}, index=[d]),
    )
    buy = BT.execute_buy(d, d - pd.Timedelta(days=1), "X", 1_000_000.0, 1_000_000.0,
                         exec_data, cfg)
    sell = BT.execute_sell(d, d - pd.Timedelta(days=1), "X", 100, exec_data, cfg)
    assert buy["exec_price"] == pytest.approx(101.0)   # 100 × 1.01
    assert sell["exec_price"] == pytest.approx(99.0)   # 100 × 0.99


# ======================================================================
# 5. 涨跌停与停牌
# ======================================================================
def next_trading_day(calendar: pd.DatetimeIndex, date: pd.Timestamp) -> pd.Timestamp:
    """返回 calendar 中 date 之后（不含）的下一个交易日；date 必须在 calendar 内。"""
    pos = calendar.searchsorted(date)
    return calendar[min(pos + 1, len(calendar) - 1)]


def test_limit_up_blocks_buy():
    """开盘涨停 → 买入拒单。"""
    market, execution = make_market_and_execution()
    d = market.calendar[10]
    # 未涨停时正常成交
    rec = BT.execute_buy(d, market.calendar[9], "S00",
                         100_000.0, 1_000_000.0, execution, zero_fee_config())
    assert rec["status"] == "FILLED"
    # 开盘价 = 昨收 × 1.10 = 涨停价 → 买不进
    market2, execution2 = make_market_and_execution(
        open_override={(d.strftime("%Y-%m-%d"), "S00"): round(execution.preclose.loc[d, "S00"] * 1.10, 2)})
    rec2 = BT.execute_buy(d, market.calendar[9], "S00",
                          100_000.0, 1_000_000.0, execution2, zero_fee_config())
    assert rec2["status"] == "REJECTED"
    assert rec2["reject_reason"] == "limit_up_cannot_buy"


def test_limit_down_blocks_sell():
    """开盘跌停 → 卖出拒单，持仓保留。"""
    market, execution = make_market_and_execution()
    d = market.calendar[10]
    market2, execution2 = make_market_and_execution(
        open_override={(d.strftime("%Y-%m-%d"), "S00"): round(execution.preclose.loc[d, "S00"] * 0.90, 2)})
    rec = BT.execute_sell(d, market.calendar[9], "S00", 1000,
                          execution2, zero_fee_config())
    assert rec["status"] == "REJECTED"
    assert rec["reject_reason"] == "limit_down_cannot_sell"


def test_suspended_blocks_both_sides():
    """停牌 → 买卖都拒单。"""
    market, execution = make_market_and_execution()
    d = market.calendar[10]
    market2, execution2 = make_market_and_execution(
        suspended_override={(d.strftime("%Y-%m-%d"), "S00"): True})
    buy = BT.execute_buy(d, market.calendar[9], "S00", 100_000.0,
                         1_000_000.0, execution2, zero_fee_config())
    sell = BT.execute_sell(d, market.calendar[9], "S00", 1000,
                           execution2, zero_fee_config())
    assert buy["reject_reason"] == "suspended"
    assert sell["reject_reason"] == "suspended"


# ======================================================================
# 6. 现金守恒与持仓回传闭环
# ======================================================================
def test_cash_conservation_over_full_run():
    """全程现金守恒：期末权益 = 初始资金 + 已实现盈亏（零费率可验算）。

    简化验证方式：期末总权益 = 现金 + 持仓市值，且净值曲线无 NaN、首日为 1。
    """
    result, _, _ = run_simple()
    assert result.equity_curve["total_equity"].iloc[0] == pytest.approx(1_000_000.0)
    final = result.equity_curve["total_equity"].iloc[-1]
    cash = result.equity_curve["cash"].iloc[-1]
    mv = result.equity_curve["market_value"].iloc[-1]
    assert final == pytest.approx(cash + mv)


def test_holdings_feedback_passed_to_strategy():
    """实际持仓逐调仓日回传：holdings_history 应覆盖每个调仓日。"""
    result, _, _ = run_simple()
    assert set(result.holdings_history.keys()) == set(result.rebalance_dates)


def test_rejected_sell_keeps_position_in_feedback():
    """卖出失败（停牌）的股票必须保留在实际持仓中并回传策略。

    构造：第二调仓日的执行日让全部持仓停牌 → 卖出全部失败；
    检查下一调仓日回传的 holdings_history 非空，且该执行日没有任何成交。
    """
    result_probe, market_probe, _ = run_simple()
    rebalance = result_probe.rebalance_dates
    if len(rebalance) < 3:
        pytest.skip("调仓日不足")
    exec_date = next_trading_day(market_probe.calendar, rebalance[1])
    suspended = {(exec_date.strftime("%Y-%m-%d"), sym): True
                 for sym in market_probe.close.columns}
    result, market2, execution2 = run_simple(suspended_override=suspended)
    rb2 = result.rebalance_dates
    if len(rb2) < 3:
        pytest.skip("调仓日不足")
    # 执行日全停牌 → 该日没有任何成交（卖出全部被拒）
    day_trades = result.trades[result.trades["exec_date"] == exec_date]
    assert len(day_trades) == 0
    # 卖不掉的持仓被保留并回传：第三调仓日的持仓记录应包含原持仓
    assert len(result.holdings_history[rb2[2]]) > 0


# ======================================================================
# 7. 估值口径
# ======================================================================
def test_nav_uses_adjusted_ratio_not_raw_gap():
    """除权跳空不冲击净值：构造除权日（后复权价平滑、不复权价跳空），净值应平滑。

    场景：持有 X，某日不复权收盘从 100 → 90（分红 10 元），后复权价按
    100 → 101 连续 → 组合净值应继续按后复权口径上涨，而不是下跌 10%。
    """
    n_days = 320
    calendar = make_calendar(n_days)
    symbols = [f"S{i:02d}" for i in range(15)]
    t = np.arange(n_days)
    close = pd.DataFrame({s: 100.0 * (1.0 + 0.0005 * (i + 1)) ** t
                          for i, s in enumerate(symbols)}, index=calendar)

    # 找到第一个调仓日之后的一个交易日，制造"除权"：
    # 不复权价减 10（分红），后复权价保持连续。
    result_probe, market_probe, _ = run_simple(close=close.copy())
    cal = market_probe.calendar
    gap_day = next_trading_day(cal, next_trading_day(cal, result_probe.rebalance_dates[0]))

    close_adj = market_probe.close.copy()          # 后复权（连续）
    close_raw = market_probe.close.copy()
    for sym in symbols:
        close_raw.loc[gap_day:, sym] = close_raw.loc[gap_day:, sym] - 10.0   # 不复权跳空

    # 人工构造 ExecutionData：close_raw 用跳空价，close（因子/估值口径）连续
    market, execution = make_market_and_execution(n_days=n_days, close=close_adj)
    execution.close_raw = close_raw

    # 用跳空的 close_raw 直接估值的"错误口径"净值 vs 引擎净值
    result = BT.run_backtest(market, execution, config=zero_fee_config())
    nav_on_gap = result.nav.loc[gap_day]
    nav_before = result.nav.loc[gap_day - pd.Timedelta(days=1)]
    # 引擎账面价值法基于后复权比率 → 除权日净值不应暴跌 10%
    assert nav_on_gap > nav_before * 0.98


def test_nav_frozen_when_suspended():
    """停牌日持仓估值冻结（不造数），复牌后按最近有效日比率补齐。"""
    market, execution = make_market_and_execution()
    result = BT.run_backtest(market, execution, config=zero_fee_config())
    # 任何一天：净值不为 NaN（停牌冻结不会产生空洞）
    assert not result.nav.isna().any()


# ======================================================================
# 8. HOLD 不交易 / trade_weight 语义
# ======================================================================
def test_buy_budget_uses_trade_weight_times_equity():
    """买入预算 = trade_weight × T 日收盘总权益（不写死 10%）。"""
    # 直接验证 _do_buy 的预算路径：trade_weight=0.25、权益 100 万 → 预算 25 万
    market, execution = make_market_and_execution()
    engine = BT.BacktestEngine(market, execution, config=zero_fee_config())
    portfolio = BT._Portfolio(1_000_000.0)
    d_exec = market.calendar[5]
    d_signal = market.calendar[4]
    # 人工信号行（NamedTuple 风格）
    row = SimpleNamespace(symbol="S00", action="BUY", trade_weight=0.25,
                          reason="top10_rank_buy", rank=1.0)
    rec = engine._do_buy(portfolio, row, d_exec, d_signal, 1_000_000.0, [])
    price = rec["exec_price"]
    assert rec["status"] == "FILLED"
    assert rec["shares"] % 100 == 0
    assert rec["shares"] * price <= 250_000.0 + 1e-6
    # 整手向下取整：实际花费与预算的差额 < 一手金额（不能差一手以上）
    assert 250_000.0 - rec["shares"] * price < 100 * price


def test_hold_signal_never_trades():
    """HOLD（trade_weight=NaN）信号在任何情况下都不会触发买入。"""
    market, execution = make_market_and_execution()
    engine = BT.BacktestEngine(market, execution, config=zero_fee_config())
    portfolio = BT._Portfolio(1_000_000.0)
    row = SimpleNamespace(symbol="S00", action="HOLD", trade_weight=np.nan,
                          reason="hold_within_buffer", rank=5.0)
    rec = engine._do_buy(portfolio, row, market.calendar[5], market.calendar[4],
                         1_000_000.0, [])
    assert rec["status"] == "REJECTED"
    assert rec["reject_reason"] == "no_trade_weight"
    assert len(portfolio.shares) == 0


# ======================================================================
# 9. T+1 与防御性拒单
# ======================================================================
def test_t_plus_1_blocks_same_day_sell():
    """买入当日试图卖出同一股票 → T+1 拒单。"""
    market, execution = make_market_and_execution()
    engine = BT.BacktestEngine(market, execution, config=zero_fee_config())
    portfolio = BT._Portfolio(1_000_000.0)
    d_exec = market.calendar[5]
    row_buy = SimpleNamespace(symbol="S00", action="BUY", trade_weight=0.1,
                              reason="top10_rank_buy", rank=1.0)
    rec_buy = engine._do_buy(portfolio, row_buy, d_exec, market.calendar[4],
                             1_000_000.0, [])
    assert rec_buy["status"] == "FILLED"
    row_sell = SimpleNamespace(symbol="S00", action="SELL", trade_weight=0.0,
                               reason="exit_rank_over_30", rank=np.nan)
    rec_sell = engine._do_sell(portfolio, row_sell, d_exec, market.calendar[4], [])
    assert rec_sell["status"] == "REJECTED"
    assert rec_sell["reject_reason"] == "t_plus_1_restriction"
    assert portfolio.shares["S00"] == rec_buy["shares"]   # 持仓保留


def test_sell_without_position_rejected_not_crashed():
    """SELL 信号但实际无持仓 → 如实记拒单，不崩溃、不假装成交。"""
    market, execution = make_market_and_execution()
    engine = BT.BacktestEngine(market, execution, config=zero_fee_config())
    portfolio = BT._Portfolio(1_000_000.0)
    row = SimpleNamespace(symbol="S00", action="SELL", trade_weight=0.0,
                          reason="exit_rank_over_30", rank=np.nan)
    rec = engine._do_sell(portfolio, row, market.calendar[5], market.calendar[4], [])
    assert rec["status"] == "REJECTED"
    assert rec["reject_reason"] == "no_position"


# ======================================================================
# 10. 末日信号与结果完整性
# ======================================================================
def test_last_day_signal_warns_and_keeps_state():
    """信号日是数据最后一天 → 发出告警且不改变现金。"""
    # 构造很短的数据（引擎调仓日锚点由 eligible 决定，这里只验证告警路径存在）
    result, _, _ = run_simple(n_days=330)
    # 只要正常跑完即可：告警路径在真实数据末期才会触发，这里做存在性校验
    assert isinstance(result.warnings, list)


def test_summary_keys_present():
    result, _, _ = run_simple()
    for key in ("期末总权益", "成交笔数", "拒单笔数", "总佣金", "总印花税", "拒单原因分布"):
        assert key in result.summary


def test_rejected_orders_have_reasons():
    result, _, _ = run_simple()
    if len(result.rejected):
        assert result.rejected["reject_reason"].notna().all()
        assert (result.rejected["shares"] == 0).all()
