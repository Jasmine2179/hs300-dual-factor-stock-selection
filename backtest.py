# -*- coding: utf-8 -*-
"""C 成员交付：回测引擎（backtest.py）v1.0.0

======================================================================
这个文件是做什么的
======================================================================
给定 B 成员提供的 MarketData（因子口径行情）与 ExecutionData（执行行情），
以及 A 成员 strategy.py 产生的交易信号，本模块模拟真实交易：

    - T 日收盘出信号，T+1 开盘价成交
    - T+1（当天买入的股票当天不能再卖）
    - 涨停买不进、跌停卖不出
    - 停牌不可成交（卖出失败保留持仓，下一个调仓日再试）
    - 100 股整手取整，不足一手跳过
    - 佣金（含最低 5 元）、印花税（仅卖出）、过户费、滑点
    - 逐日更新现金、持仓市值、净值

本模块【只负责执行与记账】，不产生任何选股信号：
所有 BUY/HOLD/SELL 都来自 A 的 generate_signals()，本模块不复制、
不另写第二套买卖规则（这是接口文档 §1 的硬性分工）。

======================================================================
估值口径（本模块最重要的设计决策，需全组知悉）
======================================================================
成交与现金一律使用【不复权】价格（真实可成交价）；
持仓估值使用"账面价值法"：

    1. 买入成交当日：账面价值 = 成交股数 × 当日不复权收盘价；
    2. 此后每个交易日：账面价值 ×= 后复权收盘价(t) / 后复权收盘价(最近有效日)；
    3. 停牌/数据缺失日：账面价值冻结，不造数。

为什么这样做（回应 DATA_SOURCE.md §8 第 3 条待确认事项）：
    若直接用"股数 × 不复权收盘价"估值，除权日价格跳空会让净值凭空下跌；
    后复权价比率是含分红再投资的真实日收益率，用它滚动估值：
    - 除权日净值不跳空；
    - 收益率与净值比例完全正确（绝对值有常数缩放，不影响收益率与指标）；
    - 跨停牌区间用"最近有效日"比率，复牌首日不丢收益。

======================================================================
与 A 模块的对接方式（实际持仓模式，逐调仓日闭环）
======================================================================
    for T in rebalance_dates:
        signals_T = generate_signals(market, cfg, start=T, end=T,
                                     holdings_by_date={T: 实际持仓}, factors=factors)
        在 T+1 开盘执行 signals_T（SELL → BUY → HOLD 顺序）
        逐日估值记账
    下一个调仓日把新的实际持仓回传

为什么逐日单独调用而不是一次性生成全部信号：
    涨停/停牌会导致实际持仓偏离目标组合，必须把真实持仓反馈给策略，
    否则策略会"假装买进去了"（《沪深双因子动态选股说明书》§7）。

======================================================================
模块内部分区
======================================================================
    第一部分  交易费率与执行配置 BacktestConfig
    第二部分  回测结果结构 BacktestResult
    第三部分  执行行情校验
    第四部分  单笔委托执行（卖出 / 买入）
    第五部分  逐日估值记账
    第六部分  回测主引擎 BacktestEngine
    第七部分  便捷入口 run_backtest()
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set

import numpy as np
import pandas as pd

# A 的策略模块是唯一信号来源：动作常量与优先级从这里取，杜绝裸字符串
from strategy import (  # noqa: F401
    ACTION_BUY, ACTION_HOLD, ACTION_SELL, ACTION_PRIORITY,
    MarketData, StrategyConfig, generate_signals, prepare_factors,
    get_rebalance_dates,
)

__version__ = "1.0.0"

__all__ = [
    "BacktestConfig", "BacktestResult", "BacktestEngine", "run_backtest",
]

# 交易记录的列名与顺序（D/E 依赖，改动需同步说明文档）
TRADE_COLUMNS = [
    "signal_date",    # 信号日期 T（收盘后生成）
    "exec_date",      # 执行日期 T+1（开盘成交）
    "symbol",         # 股票代码
    "side",           # BUY / SELL
    "status",         # FILLED / REJECTED
    "shares",         # 成交股数（REJECTED 时为 0）
    "exec_price",     # 执行价 = 开盘价 × (1 ± 滑点)，REJECTED 时为 NaN
    "gross_amount",   # 成交金额 = 股数 × 执行价
    "commission",     # 佣金（含最低 5 元）
    "stamp_tax",      # 印花税（仅卖出收取）
    "transfer_fee",   # 过户费（双边）
    "net_cash",       # 现金净变动（卖出为正、买入为负）
    "signal_reason",  # A 给出的信号原因（如 top10_rank_buy）
    "reject_reason",  # 拒单原因（成交失败时非空）
]

# 印花税口径：2023-08-28 起证券交易印花税减半（0.1% → 0.05%，仅卖出方）
STAMP_TAX_CUT_DATE = pd.Timestamp("2023-08-28")


# ======================================================================
# 第一部分：执行配置
# ======================================================================
@dataclass(frozen=True)
class BacktestConfig:
    """回测引擎的全部执行参数。

    为什么也用 frozen dataclass：
        与 A 的 StrategyConfig 同一哲学——费率口径一旦开跑不允许中途改，
        防止"跑出不好看的结果就调低手续费"这类事后调整。

    费率取值说明（课程级近似，答辩时可说明）：
        - 佣金万 2.5、单笔最低 5 元：主流券商普通账户水平；
        - 印花税仅卖出收取，2023-08-28 起由 0.1% 减半至 0.05%；
        - 过户费万 0.1、双边收取（2022-04-29 起现行标准）；
        - 滑点 0.1%：开盘价撮合的保守冲击成本估计。
    """

    initial_capital: float = 1_000_000.0   # 初始资金（元）
    commission_rate: float = 0.00025       # 佣金率（双边）
    min_commission: float = 5.0            # 单笔最低佣金（元）
    stamp_tax_rate: float = 0.001          # 印花税率（仅卖出，2023-08-28 前）
    stamp_tax_rate_after_cut: float = 0.0005   # 印花税率（2023-08-28 起）
    transfer_fee_rate: float = 0.00001     # 过户费率（双边）
    slippage_rate: float = 0.001           # 滑点：买入上浮 / 卖出下浮
    lot_size: int = 100                    # 一手股数（A 股整手交易）

    def __post_init__(self) -> None:
        if self.initial_capital <= 0:
            raise ValueError(f"initial_capital 必须为正数，当前为 {self.initial_capital!r}")
        for name in ("commission_rate", "stamp_tax_rate", "stamp_tax_rate_after_cut",
                     "transfer_fee_rate", "slippage_rate"):
            value = getattr(self, name)
            if value < 0 or value >= 0.05:
                raise ValueError(f"{name} 必须在 [0, 0.05) 内，当前为 {value!r}")
        if self.min_commission < 0:
            raise ValueError("min_commission 不能为负")
        if self.lot_size <= 0 or self.lot_size % 100 != 0:
            raise ValueError(f"lot_size 必须是 100 的整数倍（A 股整手交易），当前为 {self.lot_size!r}")

    def stamp_tax(self, exec_date: pd.Timestamp) -> float:
        """按执行日期返回卖出印花税率（2023-08-28 减半口径）。"""
        if exec_date >= STAMP_TAX_CUT_DATE:
            return self.stamp_tax_rate_after_cut
        return self.stamp_tax_rate


# ======================================================================
# 第二部分：回测结果结构
# ======================================================================
@dataclass
class BacktestResult:
    """run() 的全部输出，D/E 直接消费。

    nav            : Series（index=交易日）—— 组合净值，首日=1.0，逐日覆盖全部交易日
    equity_curve   : DataFrame（date / cash / market_value / total_equity / nav）
    trades         : DataFrame—— 全部【成交】记录（status=FILLED），列见 TRADE_COLUMNS
    rejected       : DataFrame—— 全部【拒单/未成交】记录（status=REJECTED），含原因
    holdings_history : dict{调仓日: 实际持仓集合}—— 回传给策略的持仓轨迹
    daily_shares   : dict{交易日: {股票: 股数}}—— 逐日持仓明细（末段抽查用）
    rebalance_dates: List[Timestamp]—— 实际发生信号处理的调仓日
    warnings       : List[str]—— 引擎运行期间的口径提示（如末日信号无法执行）
    summary        : dict—— 端到端摘要（期末权益、成交笔数、拒单统计等）
    """

    nav: pd.Series
    equity_curve: pd.DataFrame
    trades: pd.DataFrame
    rejected: pd.DataFrame
    holdings_history: Dict[pd.Timestamp, Set[str]]
    daily_shares: Dict[pd.Timestamp, Dict[str, int]]
    rebalance_dates: List[pd.Timestamp]
    warnings: List[str]
    summary: Dict[str, object]


# ======================================================================
# 第三部分：执行行情校验
# ======================================================================
def _check_aligned_matrix(df: pd.DataFrame, market: MarketData, name: str) -> None:
    """校验一张执行行情矩阵与 MarketData 逐日逐列完全对齐。

    为什么如此严格：
        C 的成交模拟按 (日期, 代码) 直接取开盘价/停牌状态，
        若执行行情与因子行情索引或列序不一致，会静默取错格子——
        这种错从结果上几乎看不出来，必须在入口拦住。
    """
    if not isinstance(df, pd.DataFrame):
        raise ValueError(f"ExecutionData.{name} 必须是 DataFrame")
    if not df.index.equals(market.calendar):
        raise ValueError(f"ExecutionData.{name} 的索引必须与 MarketData.calendar 完全一致")
    if list(df.columns) != list(market.close.columns):
        raise ValueError(f"ExecutionData.{name} 的列必须与 MarketData.close.columns 完全一致（含顺序）")


def validate_execution_data(execution, market: MarketData) -> None:
    """校验 B 提供的 ExecutionData 全部七个矩阵。

    接受 B 的 ExecutionData 实例，或任何具有同名字段的对象/Mapping
    （降低耦合：测试可以直接传 SimpleNamespace，不必 import data_loader）。
    """
    if execution is None:
        raise ValueError("execution 不能为空：回测引擎需要执行行情才能模拟成交")
    if hasattr(execution, "keys") and callable(getattr(execution, "keys", None)):
        get = lambda k: execution[k]  # noqa: E731  Mapping 风格
    else:
        get = lambda k: getattr(execution, k)  # noqa: E731  对象属性风格

    required = ("open", "close_raw", "preclose", "is_suspended", "is_st",
                "limit_up", "limit_down")
    missing = [k for k in required if get(k) is None]
    if missing:
        raise ValueError(f"ExecutionData 缺少字段：{missing}")

    for key in required:
        df = get(key)
        _check_aligned_matrix(df, market, key)

    # 价格矩阵：已填的值必须为正（停牌/无行情为 NaN，合法）
    for key in ("open", "close_raw", "preclose"):
        vals = get(key).to_numpy(dtype="float64")
        filled = vals[~np.isnan(vals)]
        if len(filled) and ((filled <= 0).any() or not np.isfinite(filled).all()):
            raise ValueError(f"ExecutionData.{key} 含 0/负数/inf（无行情请填 NaN）")

    # 布尔矩阵：不允许 NaN（停牌状态必须是明确的是/否，与 membership 同一哲学）
    for key in ("is_suspended", "is_st"):
        df = get(key)
        if df.isna().any().any():
            raise ValueError(f"ExecutionData.{key} 不允许 NaN（无记录请置 True=不可成交，契约见 DATA_SOURCE §4）")


# ======================================================================
# 第四部分：单笔委托执行
# ======================================================================
def _can_trade_at_open(execution, date: pd.Timestamp, symbol, is_buy: bool) -> tuple:
    """判定某股票在某日开盘能否成交。

    返回 (可否成交, 拒单原因)。规则：
        - 停牌（is_suspended=True）或开盘价缺失 → 不可成交；
        - 买入：开盘价 >= 涨停价 → 涨停买不进；
        - 卖出：开盘价 <= 跌停价 → 跌停卖不出；
        - 涨跌停价缺失（如 preclose 缺失）→ 保守拒单。

    判定基准是【开盘价】：本引擎只在开盘撮合，
    盘中触及涨跌停但开盘未触的情形按可成交处理（课程级近似，答辩可说明）。
    """
    open_price = execution.open.at[date, symbol]
    if pd.isna(open_price) or open_price <= 0:
        return False, "no_open_price"

    if bool(execution.is_suspended.at[date, symbol]):
        return False, "suspended"

    limit = execution.limit_up.at[date, symbol] if is_buy else execution.limit_down.at[date, symbol]
    if pd.isna(limit) or limit <= 0:
        return False, "missing_limit_price"

    # 1e-6 容差吸收交易所四舍五入带来的边界误差
    if is_buy and open_price >= limit - 1e-6:
        return False, "limit_up_cannot_buy"
    if (not is_buy) and open_price <= limit + 1e-6:
        return False, "limit_down_cannot_sell"

    return True, ""


def _commission_fee(amount: float, config: BacktestConfig) -> float:
    """佣金 = max(成交金额 × 佣金率, 最低佣金)。"""
    return max(amount * config.commission_rate, config.min_commission)


def execute_sell(date: pd.Timestamp, signal_date: pd.Timestamp, symbol: str,
                 shares: int, execution, config: BacktestConfig) -> dict:
    """在 T+1 开盘尝试卖出全部持股，返回一行交易记录。

    卖出金额 = 股数 × 开盘价 × (1 - 滑点)，费用 = 佣金 + 印花税 + 过户费。
    跌停 / 停牌 / 无行情 → 拒单，持仓保留（由主循环负责回传策略）。
    """
    ok, reason = _can_trade_at_open(execution, date, symbol, is_buy=False)
    if not ok:
        return _rejected_row(signal_date, date, symbol, "SELL", reason)

    raw_open = float(execution.open.at[date, symbol])
    exec_price = round(raw_open * (1.0 - config.slippage_rate), 2)
    gross = shares * exec_price
    commission = _commission_fee(gross, config)
    stamp = gross * config.stamp_tax(date)
    transfer = gross * config.transfer_fee_rate
    net_cash = gross - commission - stamp - transfer

    return {
        "signal_date": signal_date, "exec_date": date, "symbol": symbol,
        "side": "SELL", "status": "FILLED", "shares": shares,
        "exec_price": exec_price, "gross_amount": gross,
        "commission": commission, "stamp_tax": stamp, "transfer_fee": transfer,
        "net_cash": net_cash, "signal_reason": "", "reject_reason": "",
    }


def execute_buy(date: pd.Timestamp, signal_date: pd.Timestamp, symbol: str,
                target_amount: float, available_cash: float, execution,
                config: BacktestConfig) -> dict:
    """在 T+1 开盘尝试买入，返回一行交易记录。

    预算 = trade_weight × T 日收盘总权益（由主循环传入 target_amount）。
    股数 = floor(预算 / 执行价 / 100) × 100；不足一手或现金不足 → 拒单留现金。
    涨停 / 停牌 / 无行情 → 拒单。
    """
    ok, reason = _can_trade_at_open(execution, date, symbol, is_buy=True)
    if not ok:
        return _rejected_row(signal_date, date, symbol, "BUY", reason)

    if target_amount <= 0:
        return _rejected_row(signal_date, date, symbol, "BUY", "non_positive_budget")

    raw_open = float(execution.open.at[date, symbol])
    exec_price = round(raw_open * (1.0 + config.slippage_rate), 2)

    # 100 股整手向下取整；不足一手买不了
    shares = math.floor(target_amount / exec_price / config.lot_size) * config.lot_size
    if shares < config.lot_size:
        return _rejected_row(signal_date, date, symbol, "BUY", "less_than_one_lot")

    gross = shares * exec_price
    commission = _commission_fee(gross, config)
    transfer = gross * config.transfer_fee_rate
    total_cost = gross + commission + transfer

    # 契约（STRATEGY_INTERFACE §6）：现金不足 → 跳过，这笔钱留作现金。
    # 不做部分成交：部分成交会让"等权买入"名存实亡，且与策略研究口径不一致。
    if total_cost > available_cash:
        return _rejected_row(signal_date, date, symbol, "BUY", "insufficient_cash")

    net_cash = -total_cost
    return {
        "signal_date": signal_date, "exec_date": date, "symbol": symbol,
        "side": "BUY", "status": "FILLED", "shares": shares,
        "exec_price": exec_price, "gross_amount": gross,
        "commission": commission, "stamp_tax": 0.0, "transfer_fee": transfer,
        "net_cash": net_cash, "signal_reason": "", "reject_reason": "",
    }


def _rejected_row(signal_date, exec_date, symbol, side, reason) -> dict:
    """构造一行拒单记录（shares=0，费用全 0），保证记录表列结构稳定。"""
    return {
        "signal_date": signal_date, "exec_date": exec_date, "symbol": symbol,
        "side": side, "status": "REJECTED", "shares": 0, "exec_price": np.nan,
        "gross_amount": 0.0, "commission": 0.0, "stamp_tax": 0.0,
        "transfer_fee": 0.0, "net_cash": 0.0, "signal_reason": "",
        "reject_reason": reason,
    }


# ======================================================================
# 第五部分：逐日估值记账
# ======================================================================
class _Portfolio:
    """组合内部账本：现金、持股数、每只持仓的账面价值。

    账面价值法（见模块 docstring「估值口径」）：
        - 成交日按真实金额入账；
        - 非成交日按后复权收盘价比率滚动；
        - 停牌冻结；复牌按"最近有效日→当日"的一次性比率补齐。
    """

    def __init__(self, initial_capital: float):
        self.cash = float(initial_capital)
        self.shares: Dict[str, int] = {}          # 股票 → 持股数
        self.book_value: Dict[str, float] = {}    # 股票 → 账面价值（估值口径）
        self.last_adj: Dict[str, float] = {}      # 股票 → 最近一次估值用的后复权价
        self.last_buy_date: Dict[str, pd.Timestamp] = {}  # T+1 检查用

    @property
    def holdings(self) -> Set[str]:
        """当前实际持仓（股数 > 0 的股票）。回传给策略的就是它。"""
        return {s for s, n in self.shares.items() if n > 0}

    def market_value(self) -> float:
        return float(sum(self.book_value.values()))

    def total_equity(self) -> float:
        return self.cash + self.market_value()

    def mark_one(self, symbol: str, date: pd.Timestamp, close_adj_row) -> None:
        """把一只持仓的账面价值滚动到 date 收盘。

        - 当日后复权价有效且历史上有基准价 → 按比率滚动（跨停牌取最近有效日）；
        - 当日后复权价缺失（停牌/数据洞）→ 冻结，不造数；
        - 没有基准价（买入当日收盘也缺数据）→ 以成交价兜底。
        """
        if symbol not in self.book_value or self.book_value[symbol] <= 0:
            return
        try:
            adj_today = close_adj_row[symbol]
        except KeyError:
            return
        if pd.isna(adj_today) or adj_today <= 0:
            return  # 停牌 / 数据缺失 → 账面价值冻结
        base = self.last_adj.get(symbol)
        if base is not None and base > 0:
            self.book_value[symbol] *= float(adj_today) / base
        self.last_adj[symbol] = float(adj_today)

    def mark_all(self, date: pd.Timestamp, close_adj: pd.DataFrame) -> None:
        """把全部持仓滚动到 date 收盘（逐日估值循环的核心一步）。"""
        if not self.book_value:
            return
        try:
            row = close_adj.loc[date]
        except KeyError:
            return
        for symbol in list(self.book_value.keys()):
            self.mark_one(symbol, date, row)


# ======================================================================
# 第六部分：回测主引擎
# ======================================================================
class BacktestEngine:
    """逐调仓日闭环的回测引擎。

    用法（两行）：
        engine = BacktestEngine(market, execution)
        result = engine.run()

    前置条件：
        market     : A 契约的 MarketData（B 的 load_market_data 产出）
        execution  : B 的 ExecutionData（或同字段对象），已与 market 对齐
    """

    def __init__(self, market: MarketData, execution,
                 config: Optional[BacktestConfig] = None,
                 strategy_config: Optional[StrategyConfig] = None):
        validate_execution_data(execution, market)
        self.market = market
        self.execution = execution
        self.config = config or BacktestConfig()
        self.strategy_config = strategy_config or StrategyConfig.official()

        self.calendar = market.calendar
        self._position_of = {d: i for i, d in enumerate(self.calendar)}

    # ------------------------------------------------------------------
    # 主流程
    # ------------------------------------------------------------------
    def run(self, initial_holdings: Optional[Iterable[str]] = None) -> BacktestResult:
        """执行完整回测，返回 BacktestResult。

        逐调仓日流程（STRATEGY_INTERFACE §6 的工程实现）：
            1. T 日收盘：把实际持仓回传给 generate_signals 取当日信号；
            2. T+1 开盘：按 SELL → BUY → HOLD 顺序撮合；
            3. 每个交易日收盘：滚动估值、记录净值。
        """
        cfg = self.config
        warnings_list: List[str] = []
        portfolio = _Portfolio(cfg.initial_capital)
        if initial_holdings:
            portfolio.shares = {str(s): 0 for s in initial_holdings}  # 占位：初始持仓只记名单，股数为 0
            warnings_list.append(
                "initial_holdings 只支持股票名单（股数按 0 处理，不参与卖出）。"
                "如需中途接续回测，请扩展引擎以接受初始股数与现金。")

        # 因子面板只算一次（说明书 §7：prepare_factors 可复用）
        factors = prepare_factors(self.market, self.strategy_config)
        rebalance_dates = get_rebalance_dates(
            self.calendar, factors["eligible"], self.strategy_config)

        trade_rows: List[dict] = []
        equity_rows: List[dict] = []
        holdings_history: Dict[pd.Timestamp, Set[str]] = {}
        daily_shares: Dict[pd.Timestamp, Dict[str, int]] = {}
        processed_rebalance: List[pd.Timestamp] = []

        equity_at_signal: Optional[float] = None
        rebalance_set = set(rebalance_dates)

        for t_index, date in enumerate(self.calendar):
            is_rebalance_day = date in rebalance_set

            # ---------- ① 调仓日 T 收盘：取信号 ----------
            if is_rebalance_day:
                holdings = portfolio.holdings
                holdings_history[date] = set(holdings)
                signals = self._signals_for(date, holdings, factors)
                processed_rebalance.append(date)
                # 买入预算基准：T 日收盘总权益（契约 §6 第 2 条）
                equity_at_signal = portfolio.total_equity()

                # ② T+1 开盘撮合（SELL → BUY → HOLD）
                exec_index = t_index + 1
                if exec_index >= len(self.calendar):
                    warnings_list.append(
                        f"信号日 {date.date()} 是数据最后一天，T+1 不存在，"
                        "本组信号未执行（持仓与现金保持不变）。")
                    signals_exec = []
                    exec_date = None
                else:
                    exec_date = self.calendar[exec_index]
                    signals_exec = self._sorted_actions(signals)

                for row in signals_exec:
                    action = row.action
                    symbol = str(row.symbol)
                    if action == ACTION_SELL:
                        trade_rows.append(self._do_sell(
                            portfolio, row, exec_date, date, trade_rows))
                    elif action == ACTION_BUY:
                        trade_rows.append(self._do_buy(
                            portfolio, row, exec_date, date,
                            equity_at_signal, trade_rows))
                    # HOLD：完全不交易（trade_weight=NaN 即再平衡禁令）

                # T+1 收盘前：执行日当天也正常走到下面的估值步骤

            # ---------- ③ 每日收盘：估值记账 ----------
            portfolio.mark_all(date, self.market.close)

            equity_rows.append({
                "date": date,
                "cash": portfolio.cash,
                "market_value": portfolio.market_value(),
                "total_equity": portfolio.total_equity(),
                "nav": portfolio.total_equity() / cfg.initial_capital,
            })
            daily_shares[date] = dict(portfolio.shares)

        nav = pd.Series(
            [r["nav"] for r in equity_rows],
            index=pd.DatetimeIndex([r["date"] for r in equity_rows]),
            name="nav", dtype="float64")
        equity_curve = pd.DataFrame(equity_rows).set_index("date")

        trades = self._frame_from_rows(trade_rows, filled_only=True)
        rejected = self._frame_from_rows(trade_rows, filled_only=False, rejected_only=True)

        summary = self._build_summary(
            portfolio, trades, rejected, equity_curve, processed_rebalance)

        return BacktestResult(
            nav=nav, equity_curve=equity_curve, trades=trades, rejected=rejected,
            holdings_history=holdings_history, daily_shares=daily_shares,
            rebalance_dates=processed_rebalance, warnings=warnings_list,
            summary=summary)

    # ------------------------------------------------------------------
    # 信号获取（实际持仓模式，逐调仓日闭环）
    # ------------------------------------------------------------------
    def _signals_for(self, date: pd.Timestamp, holdings: Set[str],
                     factors: dict) -> pd.DataFrame:
        """单调仓日生成信号：start=end=T，持仓字典覆盖 T。

        为什么每次只请求一天（说明书 §7）：
            实际持仓模式要求覆盖全部调仓日；逐日请求让"卖出失败保留的持仓"
            在下一个调仓日如实反馈给策略，策略据此重新决策。
        """
        signals = generate_signals(
            self.market, self.strategy_config,
            start=date, end=date,
            holdings_by_date={date: holdings},
            factors=factors,
        )
        return signals

    @staticmethod
    def _sorted_actions(signals: pd.DataFrame) -> List:
        """把当日信号按 SELL → BUY → HOLD 排序。

        A 的 v2.1.0 已按 ACTION_PRIORITY 排好；这里再排一次属于防御性编程：
        引擎不依赖上游排序习惯，执行顺序只由本模块显式保证。
        """
        if len(signals) == 0:
            return []
        rows = list(signals.itertuples(index=False))
        rows.sort(key=lambda r: ACTION_PRIORITY.get(r.action, 99))
        return rows

    # ------------------------------------------------------------------
    # 撮合
    # ------------------------------------------------------------------
    def _do_sell(self, portfolio: _Portfolio, row, exec_date,
                 signal_date, trade_rows: List[dict]) -> dict:
        """执行一条 SELL 信号；失败保留持仓（契约 §6 第 3 条）。"""
        symbol = str(row.symbol)
        shares = portfolio.shares.get(symbol, 0)

        if shares <= 0:
            # 防御：信号想卖但实际没仓位（例如之前买入失败）。
            # 绝不把它当成"策略没发信号"（契约 §1 的禁令），只如实记拒单。
            rec = _rejected_row(signal_date, exec_date, symbol, "SELL", "no_position")
            rec["signal_reason"] = getattr(row, "reason", "")
            return rec

        # T+1：买入当日不允许卖出（正常节奏下不会触发，防御保留）
        buy_day = portfolio.last_buy_date.get(symbol)
        if buy_day is not None and buy_day == exec_date:
            rec = _rejected_row(signal_date, exec_date, symbol, "SELL", "t_plus_1_restriction")
            rec["signal_reason"] = getattr(row, "reason", "")
            return rec

        rec = execute_sell(exec_date, signal_date, symbol, shares,
                           self.execution, self.config)
        rec["signal_reason"] = getattr(row, "reason", "")
        if rec["status"] == "FILLED":
            portfolio.cash += rec["net_cash"]
            portfolio.shares[symbol] = 0
            portfolio.book_value.pop(symbol, None)
            portfolio.last_adj.pop(symbol, None)
            portfolio.last_buy_date.pop(symbol, None)
        return rec

    def _do_buy(self, portfolio: _Portfolio, row, exec_date,
                signal_date, equity_at_signal: float, trade_rows: List[dict]) -> dict:
        """执行一条 BUY 信号；预算 = trade_weight × T 日收盘总权益。"""
        symbol = str(row.symbol)
        trade_weight = getattr(row, "trade_weight", np.nan)

        # trade_weight 是唯一的执行依据（契约 §6 第 2 条），NaN=不交易，绝不当 10% 用
        if trade_weight is None or pd.isna(trade_weight) or trade_weight <= 0:
            rec = _rejected_row(signal_date, exec_date, symbol, "BUY", "no_trade_weight")
            rec["signal_reason"] = getattr(row, "reason", "")
            return rec

        if symbol in portfolio.holdings:
            rec = _rejected_row(signal_date, exec_date, symbol, "BUY", "already_holding")
            rec["signal_reason"] = getattr(row, "reason", "")
            return rec

        budget = float(trade_weight) * float(equity_at_signal)
        rec = execute_buy(exec_date, signal_date, symbol, budget,
                          portfolio.cash, self.execution, self.config)
        rec["signal_reason"] = getattr(row, "reason", "")

        if rec["status"] == "FILLED":
            portfolio.cash += rec["net_cash"]
            portfolio.shares[symbol] = rec["shares"]
            portfolio.last_buy_date[symbol] = exec_date
            # 买入日账面价值 = 股数 × 当日不复权收盘价（之后按后复权比率滚动）
            try:
                close_today = float(self.execution.close_raw.at[exec_date, symbol])
            except (KeyError, ValueError):
                close_today = np.nan
            if pd.isna(close_today) or close_today <= 0:
                close_today = rec["exec_price"]  # 极端情况：当日收盘缺数据，以成交价兜底
            portfolio.book_value[symbol] = rec["shares"] * close_today
            try:
                adj_today = float(self.market.close.at[exec_date, symbol])
                portfolio.last_adj[symbol] = adj_today if (pd.notna(adj_today) and adj_today > 0) else None
                if portfolio.last_adj[symbol] is None:
                    portfolio.last_adj.pop(symbol, None)
            except KeyError:
                pass
        return rec

    # ------------------------------------------------------------------
    # 结果整理
    # ------------------------------------------------------------------
    @staticmethod
    def _frame_from_rows(rows: List[dict], filled_only: bool,
                         rejected_only: bool = False) -> pd.DataFrame:
        if filled_only:
            picked = [r for r in rows if r["status"] == "FILLED"]
        elif rejected_only:
            picked = [r for r in rows if r["status"] == "REJECTED"]
        else:
            picked = rows
        return pd.DataFrame(picked, columns=TRADE_COLUMNS)

    @staticmethod
    def _build_summary(portfolio: _Portfolio, trades: pd.DataFrame,
                       rejected: pd.DataFrame, equity_curve: pd.DataFrame,
                       rebalance_dates: List[pd.Timestamp]) -> dict:
        reject_counts = {}
        if len(rejected):
            reject_counts = rejected["reject_reason"].value_counts().to_dict()
        return {
            "回测区间": [str(equity_curve.index[0].date()), str(equity_curve.index[-1].date())],
            "交易日数": int(len(equity_curve)),
            "调仓次数": len(rebalance_dates),
            "初始资金": float(equity_curve["cash"].iloc[0] + equity_curve["market_value"].iloc[0]),
            "期末总权益": float(equity_curve["total_equity"].iloc[-1]),
            "期末现金": float(portfolio.cash),
            "期末持仓": dict(portfolio.shares),
            "成交笔数": int(len(trades)),
            "买入笔数": int((trades["side"] == "BUY").sum()) if len(trades) else 0,
            "卖出笔数": int((trades["side"] == "SELL").sum()) if len(trades) else 0,
            "拒单笔数": int(len(rejected)),
            "拒单原因分布": reject_counts,
            "总佣金": float(trades["commission"].sum()) if len(trades) else 0.0,
            "总印花税": float(trades["stamp_tax"].sum()) if len(trades) else 0.0,
            "总过户费": float(trades["transfer_fee"].sum()) if len(trades) else 0.0,
        }


# ======================================================================
# 第七部分：便捷入口
# ======================================================================
def run_backtest(market: MarketData, execution,
                 config: Optional[BacktestConfig] = None,
                 strategy_config: Optional[StrategyConfig] = None,
                 initial_holdings: Optional[Iterable[str]] = None) -> BacktestResult:
    """一键回测的函数式入口（等价于 BacktestEngine(...).run(...)）。

    参数
    ----
    market           : A 契约的 MarketData（因子口径：后复权收盘价）
    execution        : B 的 ExecutionData（执行口径：不复权开/收/昨收 + 停牌 + 涨跌停）
    config           : BacktestConfig（资金、费率、滑点、整手），默认值即可跑通
    strategy_config  : A 的 StrategyConfig，默认正式配置
    initial_holdings : 初始持仓名单（可选）

    返回
    ----
    BacktestResult（nav / equity_curve / trades / rejected / summary 等）
    """
    engine = BacktestEngine(market, execution, config=config,
                            strategy_config=strategy_config)
    return engine.run(initial_holdings=initial_holdings)
