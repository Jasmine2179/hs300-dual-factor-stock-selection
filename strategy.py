# -*- coding: utf-8 -*-
"""A 成员交付：基于 12-1 长期动量与短期反转修正的沪深300动态选股策略。

Horizon-Decomposed Momentum and Short-Term Reversal Strategy

======================================================================
这个文件是做什么的
======================================================================
给定沪深300历史时点成分股、后复权收盘价、指数收盘价，本模块输出**交易信号**：
每个调仓日应该买哪些股票、继续持有哪些、卖出哪些、目标权重是多少。

本模块**只生成信号，不负责成交**。下面这些事情由 C 成员的 backtest.py 负责：
    - 次日开盘价成交
    - T+1（当天买不能当天卖）
    - 涨停买不进、跌停卖不出
    - 停牌顺延
    - 100 股整手取整
    - 手续费与滑点
这样分工的好处是：策略研究（选什么股）和执行细节（能不能成交）互不干扰。

======================================================================
策略一句话
======================================================================
Score = 0.8 × Rank(RS250_skip20) + 0.2 × Rank(REV20)
排名前 10 买入，已持有且排名 ≤30 继续持有，最多 10 只等权，每 20 个交易日调仓。

======================================================================
快速上手
======================================================================
>>> from strategy import StrategyConfig, MarketData, generate_signals
>>>
>>> market  = MarketData(close=..., index_close=..., membership=..., calendar=...)
>>> signals = generate_signals(market, StrategyConfig.official())
>>> signals.head()
   signal_date    symbol  action  target_weight  trade_weight           reason
0   2019-06-13     000783    SELL            0.0           0.0  exit_rank_over_30
1   2019-06-13     000001     BUY            0.1           0.1     top10_rank_buy

说明：同一调仓日内，信号固定按 SELL → BUY → HOLD 排列（见 ACTION_PRIORITY）。

======================================================================
模块内部分区（便于阅读与维护）
======================================================================
    第一部分  导入库与常量
    第二部分  策略参数配置 StrategyConfig
    第三部分  行情数据结构 MarketData
    第四部分  输入数据校验
    第五部分  因子计算（12-1 动量、短期反转）
    第六部分  有效股票池筛选
    第七部分  横截面排名与综合评分
    第八部分  调仓日期生成
    第九部分  持仓选择与交易信号
    第十部分  目标权重
    第十一部分 市场广度实验模块（可选，默认关闭）
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple

import numpy as np
import pandas as pd

# 模块版本号。接口或口径有任何变化都要升版本，方便组内对齐。
__version__ = "2.1.0"

__all__ = [
    # 常量（供 C 成员做分支判断，避免到处写裸字符串）
    "ACTION_BUY", "ACTION_HOLD", "ACTION_SELL", "ACTION_NO_ACTION",
    "ACTION_PRIORITY", "SIGNAL_COLUMNS", "OFFICIAL_PARAMS",
    # 配置与数据结构
    "StrategyConfig",
    "MarketData",
    # 输入校验
    "validate_input_data",
    "build_membership_from_snapshots",
    # 因子计算
    "calculate_relative_momentum",
    "calculate_short_term_reversal",
    "filter_eligible_universe",
    "calculate_cross_sectional_ranks",
    "calculate_composite_score",
    "prepare_factors",
    # 调仓与选股
    "get_rebalance_dates",
    "select_target_stocks",
    "generate_target_weights",
    "generate_signals",
    # 可选实验模块
    "MarketBreadthOverlay",
]


# ======================================================================
# 第一部分：常量
# ======================================================================
# 这些字符串常量会被写进信号表的 action 列，C 成员的 backtest.py 会按它们分支处理。
# 用常量而不是到处写裸字符串，可以避免拼写错误（例如把 "BUY" 写成 "buy"）。
ACTION_BUY = "BUY"        # 新开仓意图
ACTION_HOLD = "HOLD"      # 继续保留在目标组合，且【不交易】（详见 STRATEGY_INTERFACE.md）
ACTION_SELL = "SELL"      # 退出持仓意图
ACTION_NO_ACTION = "NO_ACTION"   # 保留值，当前不会产生

# 动作的执行优先级：数字越小越先处理。
#
# 为什么必须是 SELL 最先？
#   因为买入需要现金。同一调仓日如果既有卖出又有买入，必须先把股票卖掉拿到钱，
#   再拿这笔钱去买新的，否则会因为现金不足而买不进，回测结果与真实交易不符。
#   HOLD 不需要任何操作，放最后即可。
#
# 注意：不能依赖字符串默认排序！按字典序排是 "BUY" < "HOLD" < "SELL"，
# 会把 SELL 排到最后，正好与正确的执行顺序相反（这是 v2.0.0 的一个真实缺陷）。
ACTION_PRIORITY = {
    ACTION_SELL: 0,          # 第一步：卖出，释放现金
    ACTION_BUY: 1,           # 第二步：买入，使用现金
    ACTION_HOLD: 2,          # 第三步：不交易
    ACTION_NO_ACTION: 3,     # 保留值
}

# 信号原因，会写进 reason 列，用于人工复核"这条信号为什么出现"
REASON_BUY = "top10_rank_buy"                 # 排名 ≤10 且当前未持有 → 新买入
REASON_HOLD = "hold_within_buffer"            # 已持有且排名 ≤30 → 继续持有
REASON_HOLD_NOT_EVALUABLE = "hold_not_evaluable"  # 已持有但当日无法评估（停牌等）→ 保留
REASON_EXIT_RANK = "exit_rank_over_30"        # 已持有且排名 >30 → 卖出
REASON_EXIT_INDEX = "exit_removed_from_index" # 已持有但已不在沪深300 → 退出

# 信号表的列名与顺序。改动这里等于改接口，必须同步更新 STRATEGY_INTERFACE.md。
SIGNAL_COLUMNS = [
    "signal_date",      # 信号日期（这一天收盘后生成）
    "symbol",           # 股票代码（保持输入 close.columns 的原始形式）
    "rs250_skip20",     # 12-1 长期相对动量的原始值
    "rev20",            # 短期相对反转的原始值
    "rank_momentum",    # 动量在当日有效池内的百分位排名 (0,1]
    "rank_reversal",    # 反转在当日有效池内的百分位排名 (0,1]
    "score",            # 综合评分
    "rank",             # 综合评分的名次（1 = 最好）
    "action",           # BUY / HOLD / SELL
    "target_weight",    # 目标组合中的等权权重（信息用）
    "trade_weight",     # 本次交易需要调整到的权重（执行用，HOLD 为 NaN）
    "reason",           # 信号原因
]


# ======================================================================
# 第二部分：策略参数配置
# ======================================================================
# 正式策略的固定参数（研究阶段已经确定，正式回测中不允许偏离）。
#
# 为什么要把它们单独抽出来？
#   原来 StrategyConfig 只校验"两个权重加起来等于 1"，
#   所以 StrategyConfig(0.9, 0.1) 也能构造成功，而且没有任何提示。
#   这意味着任何人只要改一个参数，就能跑出历史收益更好的结果，
#   而报告里完全看不出用的是不是正式策略——这正是"参数窥探"的风险。
#
#   现在把正式参数集中在这里，任何偏离都会在构造时被拦住，
#   除非显式使用 StrategyConfig.experimental(...) 声明"我知道这是实验"。
OFFICIAL_PARAMS = {
    "score_weight_momentum": 0.8,   # 长期动量权重
    "score_weight_reversal": 0.2,   # 短期反转权重
    "top_n_buy": 10,                # 排名前 10 才有买入资格
    "top_n_hold": 30,               # 已持有且排名前 30 继续持有
    "max_positions": 10,            # 最多持有 10 只
    "rebalance_days": 20,           # 每 20 个市场交易日调仓
    "momentum_lookback": 250,       # 12-1 的 "12"（交易日）
    "momentum_skip": 20,            # 12-1 的 "1"（剔除最近 20 个交易日）
    "reversal_window": 20,          # 短期反转窗口
}


@dataclass(frozen=True)
class StrategyConfig:
    """策略的全部固定参数。

    为什么用 frozen=True（冻结的 dataclass）：
        策略参数是在研究阶段确定的，开发阶段不允许随手改。
        一旦实例化，尝试改属性会直接报错，从工程上防止"为了跑出好看结果而调参"。

    但 frozen 只能防"实例化之后改"，防不住"实例化的时候传别的值"。
    所以这里再加一道关卡（见 __post_init__）：
        只要核心参数偏离 OFFICIAL_PARAMS，就必须显式声明 allow_experimental=True，
        否则构造时直接报错。这样正式回测就不可能悄悄用上实验参数。

    两种标准用法：
        cfg = StrategyConfig()                 # 正式配置（等价于 .official()）
        cfg = StrategyConfig.experimental(     # 实验配置（会打印/抛出提示）
                  score_weight_momentum=0.9, score_weight_reversal=0.1)
    """

    # ---------- 评分权重（研究报告最终推荐，禁止修改）----------
    # Score = 0.8 × Rank(动量) + 0.2 × Rank(反转)
    # 研究已证明 0.9/0.1 是噪声尖峰（详见 STRATEGY_DESIGN.md），故固定 0.8/0.2
    score_weight_momentum: float = 0.8
    score_weight_reversal: float = 0.2

    # ---------- 选股与排名缓冲 ----------
    top_n_buy: int = 10        # 综合排名 ≤10 才有买入资格
    top_n_hold: int = 30       # 已持有且排名 ≤30 继续持有（这是"缓冲"）
    max_positions: int = 10    # 组合最多持有多少只股票

    # ---------- 调仓 ----------
    rebalance_days: int = 20   # 每 20 个"市场交易日"调仓（不是自然日！）

    # ---------- 因子窗口 ----------
    momentum_lookback: int = 250   # 12-1 里的 "12" 个月（按交易日算）
    momentum_skip: int = 20        # 12-1 里的 "1" 个月，即剔除最近 20 个交易日
    reversal_window: int = 20      # 短期反转的回看窗口
    # min_history 表示"从当日往前（含当日）至少需要多少根 K 线"。
    # 因为要取到 t-250 的收盘价，所以至少需要 250+1 = 251 根。
    # 这一条曾经写错过（写成 250，少一根），下面 __post_init__ 会强制校验。
    min_history: int = 251

    # ---------- 组合权重 ----------
    # "equal_full"：目标权重 w_i = 1/N（N = 目标持仓数），权重之和为 1。
    #              这是研究阶段的做法：每次买入时按 1/N 分配资金，已持仓不再平衡。
    # "equal_slot"：w_i = 1/max_positions，不足 10 只时信号层就留现金。
    weight_mode: str = "equal_full"

    # ---------- 异常持仓处理 ----------
    # 当传入的持仓里包含"不在行情矩阵中"的股票时怎么办：
    #   "error"：直接报错（默认，避免静默吞掉问题）
    #   "drop" ：从目标组合中剔除，并发出警告
    on_unknown_holdings: str = "error"

    # ---------- 可选实验模块 ----------
    # 主策略不启用市场广度仓位控制。研究结论：广度只能降回撤，不是收益预测因子。
    # 这个开关只是为了提醒：想用广度必须显式调用 MarketBreadthOverlay，不要在
    # generate_signals 里悄悄打开（那样会让主策略结果与研究报告不一致）。
    enable_breadth_overlay: bool = False

    # ---------- 实验开关（正式回测不要打开）----------
    # 当上面任何一个核心参数偏离 OFFICIAL_PARAMS 时，必须把这里设为 True，
    # 否则构造阶段就会报错。这样"用非正式参数跑最终回测"就不可能悄悄发生。
    allow_experimental: bool = False

    def __post_init__(self) -> None:
        """构造时立刻校验参数，把错误挡在最早的地方。"""
        # --- 权重必须加起来等于 1 ---
        total_weight = self.score_weight_momentum + self.score_weight_reversal
        if not np.isclose(total_weight, 1.0, atol=1e-9):
            raise ValueError(
                f"评分权重之和必须为 1，当前为 {total_weight!r}"
            )
        if self.score_weight_momentum <= 0 or self.score_weight_reversal < 0:
            raise ValueError("动量权重必须 > 0，反转权重必须 ≥ 0")

        # --- 整数参数必须为正 ---
        positive_int_fields = (
            "top_n_buy", "top_n_hold", "max_positions", "rebalance_days",
            "momentum_lookback", "momentum_skip", "reversal_window", "min_history",
        )
        for field_name in positive_int_fields:
            value = getattr(self, field_name)
            if not isinstance(value, (int, np.integer)) or value <= 0:
                raise ValueError(f"{field_name} 必须为正整数，当前为 {value!r}")

        # --- 缓冲机制要求 买入门槛 ≤ 持有门槛 ---
        if self.top_n_buy > self.top_n_hold:
            raise ValueError("top_n_buy 不应大于 top_n_hold（否则缓冲机制没有意义）")
        if self.top_n_buy > self.max_positions:
            raise ValueError("top_n_buy 不应大于 max_positions")

        # --- 12-1 因子要求 skip < lookback ---
        if self.momentum_skip >= self.momentum_lookback:
            raise ValueError("momentum_skip 必须小于 momentum_lookback")

        # --- 历史长度必须能覆盖 t-lookback ---
        # 差一根 K 线就会让 shift(lookback) 取不到值，因子静默变 NaN，
        # 表现是"策略完全不出信号"，非常难排查。所以在这里强制拦住。
        if self.min_history < self.momentum_lookback + 1:
            raise ValueError(
                f"min_history({self.min_history}) 必须 ≥ momentum_lookback + 1 "
                f"= {self.momentum_lookback + 1}，否则取不到 t-{self.momentum_lookback} 的价格"
            )

        # --- 字符串枚举检查 ---
        if self.weight_mode not in ("equal_full", "equal_slot"):
            raise ValueError("weight_mode 只能是 'equal_full' 或 'equal_slot'")
        if self.on_unknown_holdings not in ("error", "drop"):
            raise ValueError("on_unknown_holdings 只能是 'error' 或 'drop'")

        # --- 正式参数约束（本轮 P0-3 修复）---
        # 逐个比对 OFFICIAL_PARAMS，把偏离的项收集起来。
        # 只要有偏离且没有显式声明 allow_experimental，就直接报错。
        deviations = {}
        for param_name, official_value in OFFICIAL_PARAMS.items():
            current_value = getattr(self, param_name)
            if current_value != official_value:
                deviations[param_name] = (official_value, current_value)

        if deviations and not self.allow_experimental:
            detail_text = "；".join(
                f"{name}: 正式值={pair[0]}, 当前值={pair[1]}"
                for name, pair in deviations.items()
            )
            raise ValueError(
                "参数偏离正式策略配置，拒绝构造：\n  " + detail_text + "\n"
                "正式策略固定为 0.8/0.2、前10买/前30持、最多10只、20交易日调仓。\n"
                "如果确实要做参数实验，请显式声明：\n"
                "  StrategyConfig.experimental(score_weight_momentum=0.9, "
                "score_weight_reversal=0.1)\n"
                "实验配置的结果不得作为正式策略结论。"
            )

    # ---------------- 与"正式 / 实验"相关的辅助接口 ----------------
    @property
    def deviations_from_official(self) -> Dict[str, Tuple[object, object]]:
        """返回所有偏离正式策略的参数：{参数名: (正式值, 当前值)}。

        正式配置返回空字典，方便主控程序打印"当前是否为正式策略"。
        """
        result = {}
        for param_name, official_value in OFFICIAL_PARAMS.items():
            current_value = getattr(self, param_name)
            if current_value != official_value:
                result[param_name] = (official_value, current_value)
        return result

    @property
    def is_official(self) -> bool:
        """是否完全等于正式策略参数。主控程序可用它决定是否允许输出正式结论。"""
        return not self.deviations_from_official

    @classmethod
    def official(cls) -> "StrategyConfig":
        """正式策略配置（推荐在 main.py 里用这个，语义最清楚）。"""
        return cls()

    @classmethod
    def experimental(cls, **overrides) -> "StrategyConfig":
        """实验配置：允许偏离正式参数，但必须显式调用这个工厂方法。

        用法示例：
            StrategyConfig.experimental(score_weight_momentum=0.9,
                                        score_weight_reversal=0.1)

        提示：实验配置跑出来的结果不能写进正式策略结论，
              它只能用于对照研究或敏感性分析。
        """
        overrides.setdefault("allow_experimental", True)
        return cls(**overrides)

    @property
    def required_history_rows(self) -> int:
        """计算 12-1 因子所需的最少 K 线根数（含当日）。

        取 t-250 与 t-20 两个时点，最远是 t-250，所以需要 251 根。
        """
        return self.momentum_lookback + 1


# ======================================================================
# 第三部分：行情数据结构
# ======================================================================
@dataclass
class MarketData:
    """策略的唯一输入结构，由 B 成员的 data_loader.py 构造后传进来。

    四个字段的含义（这是 A 和 B 之间的契约）：

    close : DataFrame, index=交易日, columns=股票代码, 值=【后复权】收盘价
            - 停牌、未上市、无数据一律填 NaN，不要填 0
            - 必须是后复权！前复权会在每次分红后改写历史价格，
              让"过去某天的均线"受"未来是否分红"影响，等于未来函数
    index_close : Series, index=交易日, 值=沪深300指数收盘价
            - 必须覆盖全部交易日，不能有缺
    membership : DataFrame, index=交易日, columns=股票代码, 值=布尔
            - 表示"该股票在该交易日是否属于沪深300成分股"
            - 必须是【历史时点】信息，不能用今天的 300 只去代表 2019 年
            - 不允许出现 NaN 或 0/1 以外的值
    calendar : DatetimeIndex, 交易日历（升序、唯一、无时区）
    """

    close: pd.DataFrame
    index_close: pd.Series
    membership: pd.DataFrame
    calendar: pd.DatetimeIndex


# ======================================================================
# 第四部分：输入数据校验
# ======================================================================
def _as_bool_membership(membership: pd.DataFrame) -> pd.DataFrame:
    """把成分股矩阵安全地转成布尔矩阵。

    为什么单独写这个函数（P0 问题）：
        pandas 里 `np.nan` 转 bool 会得到 True！也就是说
            membership.astype(bool)
        会把"未知"当成"是成分股"，从而把不该选的股票选进来，
        还会掩盖数据缺失问题。所以必须先确认没有缺失值，再转换。

    允许的输入：
        - 真正的布尔型
        - 0/1 数值（含 0.0/1.0）
    不允许：
        - NaN、None
        - 字符串（"1"/"True" 等）
        - 0/1 以外的数值
    """
    if membership is None:
        raise ValueError(
            "membership 不能为空。如果只有当前成分股名单，禁止用于历史回测——"
            "请由 B 成员提供历史时点成分股矩阵（可用 build_membership_from_snapshots）"
        )

    # 1) 先查缺失值。这一步是关键修复：
    if membership.isna().any().any():
        bad_cells = int(membership.isna().to_numpy().sum())
        first_bad_row = membership.index[membership.isna().any(axis=1)][0]
        raise ValueError(
            f"membership 中存在 {bad_cells} 个缺失值（首个出现在 {first_bad_row.date()}）。"
            "成分股状态必须是明确的是/非，不能是未知。"
            "请检查历史成分股数据：是否某些日期没有快照？是否快照未正确展开到交易日？"
        )

    # 2) 检查数据类型与取值
    if membership.to_numpy().dtype == bool:
        return membership.astype(bool)

    values = pd.unique(membership.to_numpy().ravel())
    value_set = set(values.tolist())
    if not value_set.issubset({0, 1, 0.0, 1.0, True, False}):
        bad = sorted(value_set - {0, 1, 0.0, 1.0, True, False})
        raise ValueError(
            f"membership 只能包含 0/1 或布尔值，发现了非法取值：{bad[:10]}。"
            "注意字符串（如 '1'、'True'）也不允许，请由数据层转换。"
        )
    return membership.astype(bool)


def validate_input_data(
    market: MarketData,
    config: Optional[StrategyConfig] = None,
) -> None:
    """校验输入数据，不合法时抛出带明确原因的 ValueError。

    这里**只做检查，不做修补**。数据缺失必须由 B 成员在数据层解决，
    策略层绝不替它猜——尤其是成分股，猜错会造成幸存者偏差。
    """
    if not isinstance(market, MarketData):
        raise TypeError("market 必须是 MarketData 实例")

    cfg = config or StrategyConfig()

    # --------------------------------------------------------------
    # 1. 交易日历
    # --------------------------------------------------------------
    calendar = market.calendar
    if not isinstance(calendar, pd.DatetimeIndex):
        raise ValueError("calendar 必须是 pandas.DatetimeIndex")
    if len(calendar) == 0:
        raise ValueError("calendar 为空")
    if not calendar.is_monotonic_increasing:
        raise ValueError("calendar 必须升序排列（索引按时间从早到晚）")
    if calendar.has_duplicates:
        raise ValueError("calendar 不能包含重复日期")
    if calendar.tz is not None:
        raise ValueError(
            f"calendar 不能带时区（当前为 {calendar.tz}）。"
            "请统一使用不带时区的 naive DatetimeIndex，避免跨成员对不齐。"
        )

    # --------------------------------------------------------------
    # 2. 收盘价矩阵
    # --------------------------------------------------------------
    close = market.close
    if not isinstance(close, pd.DataFrame):
        raise ValueError("close 必须是 pandas.DataFrame（行=日期，列=股票代码）")
    if close.empty:
        raise ValueError("close 为空")
    if close.index.has_duplicates:
        raise ValueError("close.index 不能有重复日期")
    if not close.index.is_monotonic_increasing:
        raise ValueError("close.index 必须升序排列")
    if not close.index.equals(calendar):
        raise ValueError(
            "close.index 必须与 calendar 完全一致（顺序和取值都要一致）。"
            "请先对齐再传入，策略层不做重采样。"
        )
    if close.columns.has_duplicates:
        dup = close.columns[close.columns.duplicated()].tolist()
        raise ValueError(f"close 的列（股票代码）不能重复，重复的有：{dup[:10]}")
    if not all(np.issubdtype(dtype, np.number) for dtype in close.dtypes):
        bad = [c for c, d in close.dtypes.items() if not np.issubdtype(d, np.number)]
        raise ValueError(f"close 存在非数值列：{bad[:5]}")

    close_values = close.to_numpy(dtype="float64")
    if np.isinf(close_values).any():
        raise ValueError("close 中存在无穷大值（inf），请先处理成 NaN 或修正数据")
    # 收盘价必须是正数或 NaN。0 和负数都不是合法价格，会污染收益率计算。
    if (close_values <= 0).any():
        n_bad = int((close_values <= 0).sum())
        first_bad = np.argwhere(close_values <= 0)[0]
        raise ValueError(
            f"close 中有 {n_bad} 个非正数（0 或负数），"
            f"首个出现在 {close.index[first_bad[0]].date()} / "
            f"{close.columns[first_bad[1]]}。无数据请填 NaN，不要填 0。"
        )

    # --------------------------------------------------------------
    # 3. 指数收盘价
    # --------------------------------------------------------------
    index_close = market.index_close
    if not isinstance(index_close, pd.Series):
        raise ValueError("index_close 必须是 pandas.Series")
    if not index_close.index.equals(calendar):
        raise ValueError("index_close.index 必须与 calendar 完全一致")
    if index_close.isna().any():
        missing = index_close[index_close.isna()].index[:3].tolist()
        raise ValueError(f"index_close 存在缺失值（如 {missing}），请先补齐指数数据")
    index_values = index_close.to_numpy(dtype="float64")
    if not np.isfinite(index_values).all():
        raise ValueError("index_close 含非有限值（nan/inf）")
    if (index_values <= 0).any():
        raise ValueError("index_close 必须全部为正数")

    # --------------------------------------------------------------
    # 4. 成分股矩阵（P0：缺失值必须先拦住）
    # --------------------------------------------------------------
    membership = market.membership
    if not isinstance(membership, pd.DataFrame):
        raise ValueError("membership 必须是 DataFrame（历史时点成分股布尔矩阵）")
    if not membership.index.equals(calendar):
        raise ValueError("membership.index 必须与 calendar 完全一致")
    if list(membership.columns) != list(close.columns):
        raise ValueError(
            "membership.columns 必须与 close.columns 完全相同（顺序也要一致）"
        )
    # 这一句会做 NaN / 取值合法性检查，并在合法时返回布尔矩阵
    _as_bool_membership(membership)

    # --------------------------------------------------------------
    # 5. 历史长度与成分股覆盖度的数据质量提示
    # --------------------------------------------------------------
    if len(calendar) < cfg.required_history_rows:
        raise ValueError(
            f"行情只有 {len(calendar)} 个交易日，不足以计算 12-1 因子"
            f"（至少需要 {cfg.required_history_rows} 行 = momentum_lookback + 1）"
        )

    per_day_counts = membership.astype(bool).sum(axis=1)
    empty_days = per_day_counts[per_day_counts == 0]
    if len(empty_days) > 0:
        non_empty_days = per_day_counts.index[per_day_counts > 0]
        if len(non_empty_days):
            first_valid = non_empty_days[0]
            warmup = empty_days[empty_days.index < first_valid]
            gaps = empty_days[empty_days.index >= first_valid]
            if len(warmup):
                warnings.warn(
                    f"成分股数据从 {first_valid.date()} 才开始，之前的 {len(warmup)} 个交易日"
                    "属于预热期，不会产生信号（这是正常的）。",
                    RuntimeWarning, stacklevel=2,
                )
            if len(gaps):
                warnings.warn(
                    f"membership 在 {len(gaps)} 个交易日内成分为 0（首个："
                    f"{gaps.index[0].date()}），这些日期不会产生任何信号。"
                    "请确认历史成分股数据是否存在缺口。",
                    RuntimeWarning, stacklevel=2,
                )
        else:
            warnings.warn(
                "membership 全部为空——历史时点成分股数据缺失，策略不会产生任何信号。",
                RuntimeWarning, stacklevel=2,
            )


def build_membership_from_snapshots(
    snapshots: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    columns: Optional[Sequence] = None,
) -> pd.DataFrame:
    """把"成分股快照"展开成"每个交易日的成分股矩阵"。

    背景（为什么需要这个函数）：
        数据源通常只提供若干时点的成分股名单（例如 98 个快照），
        但策略需要"每一天的成分股是谁"。展开时必须保证**不使用未来信息**：

            某快照日期 D 的名单，只对它之后的交易日有效，
            直到下一个快照出现为止。

        也就是说，t 日的成分股 = "日期 ≤ t 的最近一个快照"的名单。
        这叫做 as-of 对齐（或前向填充），是时点数据的标准处理。

    绝不能做的事：
        用后面的快照去补前面的日期（那是未来函数）；
        或者把快照日期当成"生效日"而不做任何验证。

    参数
    ----
    snapshots : DataFrame，长表，必须包含 "date" 与 "symbol" 两列，
                每行表示"该快照日期这份名单里包含这只股票"。
    calendar  : 需要展开到的交易日历。
    columns   : 可选。传入"行情矩阵的列"（即 close.columns），
                函数会把结果对齐成完全相同的列与顺序，方便直接塞进 MarketData。
                如果不传，则输出"所有在快照里出现过的股票代码"，并按字符串排序。
                **强烈建议传入 columns**，否则一旦快照代码格式
                （如 "000001"）与行情代码格式（如 "000001.SZ"）不一致，
                后续 validate_input_data 会报"列不一致"，排查起来很费劲。

    返回
    ----
    DataFrame，index=calendar，columns=股票代码（布尔）。
    """
    required_cols = {"date", "symbol"}
    if not required_cols.issubset(set(snapshots.columns)):
        raise ValueError(f"snapshots 必须包含列 {required_cols}，当前为 {list(snapshots.columns)}")

    snaps = snapshots.copy()
    snaps["date"] = pd.to_datetime(snaps["date"])

    snap_index = pd.DatetimeIndex(sorted(pd.to_datetime(snaps["date"].unique())))
    if len(snap_index) == 0:
        raise ValueError("snapshots 为空")

    all_symbols = sorted(snaps["symbol"].astype(str).unique())
    symbol_pos = {s: i for i, s in enumerate(all_symbols)}

    # 预先把每个快照的成员集合整理好，避免重复筛选
    members_by_snapshot: Dict[pd.Timestamp, Set[str]] = {}
    for snap_date, group in snaps.groupby("date"):
        members_by_snapshot[pd.Timestamp(snap_date)] = set(group["symbol"].astype(str))

    result = np.zeros((len(calendar), len(all_symbols)), dtype=bool)
    # get_indexer(method="pad") = "找到不晚于当前日期的最近一个快照"（as-of 对齐）
    # 若某交易日早于第一个快照，会返回 -1，对应行保持全 False（预热期）
    positions = snap_index.get_indexer(pd.DatetimeIndex(calendar), method="pad")
    for row_i, snap_i in enumerate(positions):
        if snap_i < 0:
            continue          # 该交易日早于第一个快照 → 预热期，无成分股
        snap_date = snap_index[snap_i]
        for symbol in members_by_snapshot[snap_date]:
            col_i = symbol_pos.get(symbol)
            if col_i is not None:
                result[row_i, col_i] = True

    membership_result = pd.DataFrame(result, index=calendar, columns=all_symbols)

    # ------------------------------------------------------------------
    # 如果调用方给了"目标列"（通常是 close.columns），就把结果对齐过去。
    #
    # 为什么需要这一步：
    #   本函数天然只能输出"快照里出现过的代码"，而且统一转成字符串。
    #   如果 B 成员的 close.columns 是整数代码，或者格式不同（带 .SZ 后缀），
    #   两边列就对不上，MarketData 校验会直接失败。与其让使用者自己 reindex，
    #   不如在这里一次性对齐好，并给出明确的错误提示。
    # ------------------------------------------------------------------
    if columns is None:
        return membership_result

    target_columns = list(columns)
    target_keys = [str(c) for c in target_columns]
    available_keys = {str(c) for c in all_symbols}

    matched = [k for k in target_keys if k in available_keys]
    if len(target_columns) > 0 and len(matched) == 0:
        # 一个都对不上，几乎可以肯定是代码格式不一致（例如 "000001" vs "000001.SZ"）
        raise ValueError(
            "快照里的股票代码与目标列完全对不上，无法展开成分股矩阵。\n"
            f"  快照代码示例：{all_symbols[:3]}\n"
            f"  目标代码示例：{target_columns[:3]}\n"
            "请先统一代码格式（例如都转成 '000001.SZ' 这种形式）再调用本函数。"
        )

    # 按目标列逐列填充：对不上的列一律填 False（表示"从未属于沪深300"）
    aligned = np.zeros((len(calendar), len(target_columns)), dtype=bool)
    for col_i, key in enumerate(target_keys):
        if key in available_keys:
            aligned[:, col_i] = membership_result[key].to_numpy()

    unmatched = len(target_columns) - len(matched)
    if unmatched > 0:
        warnings.warn(
            f"有 {unmatched} 只目标列股票从未出现在任何成分股快照中，已按 False 处理。"
            "若这个数量明显偏大，请检查代码格式是否一致。",
            RuntimeWarning, stacklevel=2,
        )

    return pd.DataFrame(aligned, index=calendar, columns=target_columns)


# ======================================================================
# 第五部分：因子计算
# ======================================================================
def calculate_relative_momentum(
    close: pd.DataFrame,
    index_close: pd.Series,
    lookback: int = 250,
    skip: int = 20,
) -> pd.DataFrame:
    """计算 12-1 长期相对动量 RS250_skip20。

    公式
    ----
        RS250_skip20(t) = [Close(t-20)  / Close(t-250)  - 1]
                        - [Index(t-20)  / Index(t-250)  - 1]

    通俗解释
    --------
    看"过去约 12 个月（250 个交易日）的涨幅，但把最近 1 个月（20 个交易日）剔掉"。
    为什么要剔掉最近一个月？因为最近一个月的涨跌里包含很强的短期反转成分，
    如果把它算进动量，会让"动量"和"反转"两个因子互相打架，
    同时也会让动量因子去追逐刚刚暴涨、即将回调的股票。

    实现要点（这里很容易写错）
    ---------------------------
    * 正确写法：close.shift(20) / close.shift(250) - 1
    * 错误写法：close / close.shift(250) - 1     ← 这是"最近 250 日收益"，没有剔除
    * shift 是按"交易日历的行位置"移动，所以 t-20 与 t-250 都是交易日，不是自然日。

    关于减去指数收益的说明（重要，不要夸大它的作用）
    ------------------------------------------------
    指数收益对同一天的所有股票是**同一个常数**。减去它只是把所有股票的因子值
    整体平移相同的量，**不会改变当天的横截面排名**，因此也不改变选股结果。
    它的作用是让因子值本身有"超额收益"的经济含义，便于跨期比较与解释，
    而不是提供额外的选股能力。真正决定选股的是横截面排名的相对顺序。

    参数
    ----
    close       : DataFrame（行=交易日，列=股票代码，值=后复权收盘价）
    index_close : Series（沪深300指数收盘价）
    lookback    : 长期窗口，默认 250 个交易日
    skip        : 剔除最近多少个交易日，默认 20

    返回
    ----
    DataFrame，与 close 同形；数据不足或停牌处为 NaN。
    """
    if lookback <= 0:
        raise ValueError("lookback 必须 > 0")
    if skip < 0:
        raise ValueError("skip 必须 ≥ 0")
    if skip >= lookback:
        raise ValueError("skip 必须小于 lookback")

    # 第 1 步：个股在 [t-250, t-20] 区间内的涨幅
    stock_return = close.shift(skip) / close.shift(lookback) - 1.0
    # 第 2 步：指数在同一区间的涨幅
    index_return = index_close.shift(skip) / index_close.shift(lookback) - 1.0
    # 第 3 步：两者相减得到相对动量
    #   axis=0 表示按行（日期）对齐，把指数收益这个常数减到每一只股票上
    relative_momentum = stock_return.sub(index_return, axis=0)
    return relative_momentum.astype("float64")


def calculate_short_term_reversal(
    close: pd.DataFrame,
    index_close: pd.Series,
    window: int = 20,
) -> pd.DataFrame:
    """计算短期相对反转因子 REV20。

    公式
    ----
        RS20(t)  = [Close(t)/Close(t-20) - 1] - [Index(t)/Index(t-20) - 1]
        REV20(t) = -RS20(t)

    通俗解释
    --------
    看最近一个月这只股票相对大盘是强还是弱，然后**取反**：
    近期相对落后的股票，REV20 得分更高，即更可能入选。
    这捕捉的是 A 股的短期反转效应（跌多了会反弹）。

    实现要点
    --------
    * 必须减去指数收益！否则会把"整个市场都在跌"误判成"这只股票超跌"，
      在熊市里会把一堆只是跟随大盘下跌的股票当成反转候选。
    * REV20 = -RS20，符号不能搞反。排名时"因子值越大越好"，
      所以 REV20 越大 = 近期越弱 = 越值得买。

    参数
    ----
    close       : DataFrame（后复权收盘价）
    index_close : Series（沪深300指数收盘价）
    window      : 回看窗口，默认 20 个交易日

    返回
    ----
    DataFrame，与 close 同形；数据不足处为 NaN。
    """
    if window <= 0:
        raise ValueError("window 必须 > 0")

    stock_return = close / close.shift(window) - 1.0
    index_return = index_close / index_close.shift(window) - 1.0
    relative_return = stock_return.sub(index_return, axis=0)
    # 取相反数：近期相对弱 → REV20 高
    return (-relative_return).astype("float64")


# ======================================================================
# 第六部分：有效股票池筛选
# ======================================================================
def filter_eligible_universe(
    close: pd.DataFrame,
    membership: pd.DataFrame,
    momentum: pd.DataFrame,
    reversal: pd.DataFrame,
    config: Optional[StrategyConfig] = None,
) -> pd.DataFrame:
    """生成每个交易日的"有效股票池"（布尔矩阵）。

    一只股票要在某天进入有效池，必须同时满足 4 个条件：
        1. 当天属于沪深300历史成分股（时点口径）
        2. 当天有有效行情（收盘价非 NaN 且 > 0）
        3. 历史 K 线数量 ≥ min_history（保证 t-250 能取到）
        4. 两个因子都算得出来（非 NaN、非 inf）

    为什么要这 4 个条件：
        - 条件 1 决定"能不能买"（不是成分股就不在股票池里）
        - 条件 2 处理停牌/未上市：停牌当天没有 K 线，不能选它
        - 条件 3 防止新股历史太短、因子算不出来却混进排名
        - 条件 4 保证评分不会因为缺一个分量而失真（不做任何插补）

    参数
    ----
    close       : 后复权收盘价矩阵
    membership  : 成分股布尔矩阵（调用前必须已通过 _as_bool_membership 校验）
    momentum    : RS250_skip20 因子矩阵
    reversal    : REV20 因子矩阵
    config      : 策略参数

    返回
    ----
    DataFrame（布尔），与 close 同形。
    """
    cfg = config or StrategyConfig()

    if not (close.shape == membership.shape == momentum.shape == reversal.shape):
        raise ValueError("close / membership / momentum / reversal 的形状必须完全一致")

    # 条件 2：当天有有效行情
    has_price = close.notna() & (close > 0)

    # 条件 3：累计有效 K 线数量够不够
    #   cumsum 会在每个位置累加"到当天为止有多少根有效 K 线"
    history_count = has_price.cumsum()
    enough_history = history_count >= cfg.min_history

    # 条件 4：因子必须可算
    #   np.isfinite 同时排除 NaN 和 ±inf。
    #   这里直接把底层数组转成浮点后判断，避免用 replace() 对整张表做拷贝
    #   （1843 天 × 509 只的表，两次 replace 会白白多占内存、也多花时间）。
    momentum_valid = pd.DataFrame(
        np.isfinite(momentum.to_numpy(dtype="float64")),
        index=momentum.index, columns=momentum.columns,
    )
    reversal_valid = pd.DataFrame(
        np.isfinite(reversal.to_numpy(dtype="float64")),
        index=reversal.index, columns=reversal.columns,
    )

    # 条件 1：成分股（这里已经保证是干净的布尔矩阵，不会有 NaN 被误转成 True）
    membership_bool = membership.astype(bool)

    eligible = membership_bool & has_price & enough_history & momentum_valid & reversal_valid
    return eligible.fillna(False)


# ======================================================================
# 第七部分：横截面排名与综合评分
# ======================================================================
def calculate_cross_sectional_ranks(
    factor: pd.DataFrame,
    eligible: pd.DataFrame,
) -> pd.DataFrame:
    """在"当天有效股票池"内计算横截面百分位排名。

    核心概念：什么是横截面排名
    --------------------------
    对**某一天**，把所有有效股票的因子值排序，算出每只股票处在什么百分位。
    排名越高（越接近 1）表示这只股票当天的因子值越强。

    为什么不能对单只股票做时间序列排名
    ----------------------------------
    时间序列排名会用到"这只股票未来的因子值"来定今天的名次 → 未来函数。
    这里必须严格按行（每个交易日独立）做截面排名，即 rank(axis=1)。

    排名方向
    --------
    "因子值越大 → 排名越高"。对两个因子都成立：
        - RS250_skip20 越大 = 长期动量越强 = 越好
        - REV20 越大 = 近期相对越弱 = 越好（因为已经取了相反数）

    参数
    ----
    factor   : 因子值矩阵
    eligible : 有效池布尔矩阵

    返回
    ----
    DataFrame，取值在 (0, 1]；非有效池的位置为 NaN。
        - method="average"：并列的值得到相同排名（避免因为排序不稳定而随机选股）
        - na_option="keep"：缺失值保持 NaN，不参与排名
    """
    masked_factor = factor.where(eligible)
    ranks = masked_factor.rank(axis=1, pct=True, method="average", na_option="keep")
    return ranks.astype("float64")


def calculate_composite_score(
    rank_momentum: pd.DataFrame,
    rank_reversal: pd.DataFrame,
    config: Optional[StrategyConfig] = None,
) -> pd.DataFrame:
    """计算综合评分 Score = 0.8 × Rank(动量) + 0.2 × Rank(反转)。

    注意：只要有一个分量的排名缺失，综合评分就是 NaN。
    我们**不做任何插补**——插补等于凭空造数据，会让排名失真。

    参数
    ----
    rank_momentum : 动量的横截面百分位排名
    rank_reversal : 反转的横截面百分位排名
    config        : 策略参数（提供 0.8 / 0.2）

    返回
    ----
    DataFrame，与输入同形。
    """
    cfg = config or StrategyConfig()
    score = (
        cfg.score_weight_momentum * rank_momentum
        + cfg.score_weight_reversal * rank_reversal
    )
    # 两个分量都必须存在，否则评分为 NaN
    score = score.where(rank_momentum.notna() & rank_reversal.notna())
    return score.astype("float64")


def _symbol_sort_key(symbol) -> str:
    """把股票代码统一转成字符串，只用于"并列时排序"。

    为什么不直接用原始列标签排序：
        如果 close 的列是整数（例如 1、600000），排序结果可能和字符串排序不同，
        而且不同成员传进来的类型可能不一致。
        统一转成字符串可以保证"同样的数据一定得到同样的顺序"。

    这个函数**不会改变输出里的 symbol**（输出仍然保留原始代码形式），
    只用于内部比较大小的兜底逻辑。
    """
    return str(symbol)


def _compute_rank_matrix(
    score: pd.DataFrame,
    eligible: pd.DataFrame,
) -> pd.DataFrame:
    """为每只股票在每天算出 1..N 的名次（1 = 最好）。

    并列处理（很重要）
    -----------------
    如果两只股票评分完全相同，必须有稳定、可重现的排序规则，
    否则同样的输入可能跑出不同的持仓（这在回测里是致命问题）。
    这里的规则是：先按评分降序，评分相同再按股票代码字符串升序。

    实现注意（P0：股票代码类型问题）
    ------------------------------
    不能把列标签转成字符串后再去"匹配"原始 DataFrame 的列，
    因为如果原始列是整数类型，字符串会匹配不上，导致名次写错位置。
    正确做法：全程用**列的位置下标**（positional index）来写回，
    只在比较排序时使用字符串。
    """
    rank_matrix = pd.DataFrame(
        np.nan, index=score.index, columns=score.columns, dtype="float64"
    )
    n_symbols = score.shape[1]
    # 预先算好每列的字符串键，避免在循环里反复转换
    string_keys = np.array([_symbol_sort_key(c) for c in score.columns])
    positions = np.arange(n_symbols)

    for row_i in range(len(score)):
        score_row = score.iloc[row_i].to_numpy(dtype="float64")
        eligible_row = eligible.iloc[row_i].to_numpy(dtype=bool)
        # 只有"在有效池内 且 评分非 NaN"的股票才参与排名
        mask = eligible_row & np.isfinite(score_row)
        if not mask.any():
            continue

        # 用 DataFrame 排序：先按 score 降序，再按代码字符串升序，保证稳定
        sort_frame = pd.DataFrame({
            "position": positions[mask],          # 写回时的列位置
            "symbol_key": string_keys[mask],      # 仅用于并列时比较
            "score": score_row[mask],
        })
        sort_frame = sort_frame.sort_values(
            ["score", "symbol_key"], ascending=[False, True], kind="mergesort"
        )
        new_ranks = np.arange(1, len(sort_frame) + 1, dtype="float64")
        rank_matrix.iloc[row_i, sort_frame["position"].to_numpy()] = new_ranks

    return rank_matrix


def prepare_factors(
    market: MarketData,
    config: Optional[StrategyConfig] = None,
) -> Dict[str, pd.DataFrame]:
    """一次性算出所有因子、排名、评分，供信号生成与分析使用。

    这是模块的"计算中枢"，其他函数都基于它的返回值工作。
    单独暴露出来是为了让 D（指标）和 E（主控）可以直接拿到因子面板做分析，
    不必重复计算。

    返回字典的键
    ------------
    rs250_skip20   : 12-1 长期相对动量原始值
    rev20          : 短期相对反转原始值
    rank_momentum  : 动量的横截面百分位排名
    rank_reversal  : 反转的横截面百分位排名
    score          : 综合评分
    eligible       : 有效股票池（布尔）
    rank           : 综合评分名次（1 = 最好）
    """
    cfg = config or StrategyConfig()
    validate_input_data(market, cfg)

    # 成分股矩阵在这里统一转成干净的布尔型（含 NaN 检查）
    membership_bool = _as_bool_membership(market.membership)

    momentum = calculate_relative_momentum(
        market.close, market.index_close, cfg.momentum_lookback, cfg.momentum_skip
    )
    reversal = calculate_short_term_reversal(
        market.close, market.index_close, cfg.reversal_window
    )
    eligible = filter_eligible_universe(
        market.close, membership_bool, momentum, reversal, cfg
    )
    rank_momentum = calculate_cross_sectional_ranks(momentum, eligible)
    rank_reversal = calculate_cross_sectional_ranks(reversal, eligible)
    score = calculate_composite_score(rank_momentum, rank_reversal, cfg)
    rank = _compute_rank_matrix(score, eligible)

    return {
        "rs250_skip20": momentum,
        "rev20": reversal,
        "rank_momentum": rank_momentum,
        "rank_reversal": rank_reversal,
        "score": score,
        "eligible": eligible,
        "rank": rank,
    }


# ======================================================================
# 第八部分：调仓日期生成
# ======================================================================
def get_rebalance_dates(
    calendar: pd.DatetimeIndex,
    eligible: pd.DataFrame,
    config: Optional[StrategyConfig] = None,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
) -> List[pd.Timestamp]:
    """确定调仓日列表。

    锚点规则（P0：这是本次修复的重点）
    ----------------------------------
    调仓日必须由**完整历史**决定，不能因为回测区间不同而漂移：

        第 1 步：在【全部日历】上找第一个"有效股票池非空"的日期，这就是锚点。
        第 2 步：从锚点开始，每隔 rebalance_days 个交易日取一个调仓日。
        第 3 步：start / end **只用于截取**这个序列，不参与锚点计算。

    为什么必须这样：
        如果先按 start 截断再找锚点，那么"全样本回测"和"2025 年单年回测"
        会得到两套不同的调仓日，导致分段结果和整体结果对不上，
        也会让"样本外测试"失去意义（因为调仓节奏变了）。

    参数
    ----
    calendar : 完整交易日历
    eligible : 有效股票池（用来判断"哪一天开始能选出股票"）
    config   : 策略参数（提供 rebalance_days）
    start    : 可选，截取起点（含）
    end      : 可选，截取终点（含）

    返回
    ----
    调仓日列表（升序）。
    """
    cfg = config or StrategyConfig()

    # 校验：eligible 必须与 calendar 严格同索引。
    # 因为下面用 .to_numpy() 按"位置"取锚点，如果索引不一致会静默算错调仓日，
    # 而这种错误很难从结果上看出来（策略照样出信号，只是节奏错了）。
    if not isinstance(eligible, pd.DataFrame):
        raise ValueError("eligible 必须是 pandas.DataFrame（行=交易日，列=股票）")
    if not eligible.index.equals(calendar):
        raise ValueError("eligible.index 必须与 calendar 完全一致（顺序与取值都要一致）")

    # 第 1 步：在完整日历上找锚点（不看 start/end）
    has_any_stock = eligible.any(axis=1).to_numpy()
    candidate_indices = np.where(has_any_stock)[0]
    if len(candidate_indices) == 0:
        return []
    anchor_index = int(candidate_indices[0])

    # 第 2 步：从锚点起，每 rebalance_days 个交易日取一个
    all_rebalance_dates = [
        calendar[i]
        for i in range(anchor_index, len(calendar), cfg.rebalance_days)
    ]

    # 第 3 步：只用 start / end 截取，绝不重新计算锚点
    result = []
    for date in all_rebalance_dates:
        if start is not None and date < pd.Timestamp(start):
            continue
        if end is not None and date > pd.Timestamp(end):
            continue
        result.append(date)
    return result


# ======================================================================
# 第九部分：持仓选择与交易信号
# ======================================================================
def select_target_stocks(
    date: pd.Timestamp,
    eligible_row: pd.Series,
    rank_row: pd.Series,
    membership_row: pd.Series,
    current_holdings: Iterable[str],
    config: Optional[StrategyConfig] = None,
) -> Tuple[List[str], List[Tuple[str, str]], List[Tuple[str, str]]]:
    """在单个调仓日决定：目标持仓是谁、要买什么、要卖什么。

    这是策略的核心决策函数，规则如下（按优先级）：

        1. 已持有，但当天已不在沪深300      → 卖出（exit_removed_from_index）
        2. 已持有，综合排名 > top_n_hold    → 卖出（exit_rank_over_30）
        3. 已持有，综合排名 ≤ top_n_hold    → 继续持有（这就是"排名缓冲"）
        4. 已持有，但当天无法评估排名（停牌/缺数据）→ 继续持有，**绝不假设已卖出**
        5. 空缺席位，按名次从小到大补入"排名 ≤ top_n_buy 且未持有"的股票
        6. 目标持仓总数不超过 max_positions

    为什么要有"排名缓冲"（10 买 / 30 持）
    ------------------------------------
    如果没有缓冲（买入前 10、跌出前 10 就卖），名单会频繁抖动，
    换手率极高、交易成本吃掉大部分收益。
    缓冲的意思是：只要还排在前 30 就不卖，给持仓一点"容错空间"。
    研究结果显示，10/30 缓冲能把年换手从 10.6 倍降到 2.9 倍且收益不降。

    参数
    ----
    date              : 当前调仓日
    eligible_row      : 当日有效池（Series[bool]）
    rank_row          : 当日综合评分名次（Series[float]，1 = 最好）
    membership_row    : 当日成分股状态（Series[bool]）
    current_holdings  : 当前实际持仓的股票代码集合
    config            : 策略参数

    返回
    ----
    (targets, buys, sells)
        targets : List[str]，目标持仓（已按名次排序）
        buys    : List[(代码, 原因)]，需要新买入的
        sells   : List[(代码, 原因)]，需要卖出（只是**意图**，成交由回测引擎决定）
    """
    cfg = config or StrategyConfig()
    holdings = [str(s) for s in (current_holdings or [])]
    holdings_set = set(holdings)

    known_symbols = set(rank_row.index)
    keeps: List[str] = []
    buys: List[Tuple[str, str]] = []
    sells: List[Tuple[str, str]] = []

    # ---------- 第一步：逐只检查现有持仓 ----------
    for symbol in holdings:
        # 情况 A：这只股票不在行情矩阵里（数据里根本没有它）
        if symbol not in known_symbols:
            # P0 修复：不能静默地把它当成正常持仓（会污染等权权重的计算）。
            if cfg.on_unknown_holdings == "error":
                raise ValueError(
                    f"{date.date()} 的持仓中出现未知股票 '{symbol}'："
                    "它既不在 close 的列里，也不在有效池里。"
                    "请检查：① 该股票是否已退市并从数据中删除？"
                    "② 持仓代码格式是否与行情代码一致（如 000001 vs 000001.SZ）？"
                    "若确认要忽略它，请设置 StrategyConfig(on_unknown_holdings='drop')。"
                )
            warnings.warn(
                f"{date.date()} 的持仓 {symbol} 不在行情矩阵中，已从目标组合剔除。",
                RuntimeWarning, stacklevel=2,
            )
            continue

        # 情况 B：已不在沪深300成分股中 → 退出
        if not bool(membership_row.get(symbol, False)):
            sells.append((symbol, REASON_EXIT_INDEX))
            continue

        # 情况 C：当天排名可评估
        symbol_rank = rank_row.get(symbol, np.nan)
        if pd.isna(symbol_rank):
            # 停牌或数据缺失导致算不出因子 → 无法判断该不该卖 → 保留
            # 注意：这里**绝不能**当成卖出，否则会在停牌期间"假装卖掉"，
            # 等复牌时价格已经变了，回测结果会严重失真。
            keeps.append(symbol)
            continue

        # 情况 D：有排名，看是否在缓冲范围内
        if symbol_rank <= cfg.top_n_hold:
            keeps.append(symbol)
        else:
            sells.append((symbol, REASON_EXIT_RANK))

    # ---------- 第二步：异常情况下持仓超过上限，按名次保留最好的 ----------
    if len(keeps) > cfg.max_positions:
        keeps.sort(key=lambda s: (
            np.inf if pd.isna(rank_row.get(s, np.nan)) else float(rank_row.get(s, np.nan)),
            _symbol_sort_key(s),
        ))
        overflow = keeps[cfg.max_positions:]
        keeps = keeps[: cfg.max_positions]
        sells.extend((s, REASON_EXIT_RANK) for s in overflow)

    # ---------- 第三步：从候选里补足空缺席位 ----------
    already_sold = {s for s, _ in sells}
    candidates = rank_row[eligible_row.fillna(False)]
    # 只保留排名 ≤ top_n_buy 的（有买入资格）
    candidates = candidates[candidates <= cfg.top_n_buy].dropna()
    # 排除已持有的、以及本日已经决定卖出的（避免"刚卖掉又买回来"）
    candidates = candidates[~candidates.index.isin(holdings_set | already_sold)]
    # 按名次升序排（名次小的先买）；mergesort 保证稳定
    candidates = candidates.sort_values(kind="mergesort")

    remaining_slots = cfg.max_positions - len(keeps)
    for symbol in candidates.index[: max(0, remaining_slots)]:
        buys.append((str(symbol), REASON_BUY))

    # ---------- 第四步：整理目标持仓（按名次排序，方便复现） ----------
    targets = keeps + [s for s, _ in buys]
    targets.sort(key=lambda s: (
        np.inf if pd.isna(rank_row.get(s, np.nan)) else float(rank_row.get(s, np.nan)),
        _symbol_sort_key(s),
    ))
    return targets, buys, sells


def generate_target_weights(
    targets: Sequence[str],
    config: Optional[StrategyConfig] = None,
) -> Dict[str, float]:
    """计算目标组合的等权权重。

    语义（必须与研究报告的回测一致，见 STRATEGY_INTERFACE.md）
    ---------------------------------------------------------
    原研究回测的规则是：
        * 新买入的股票，按 w = 1/N 分配资金（N = 本次目标持仓总数）
        * **已经持有的股票不做任何再平衡**（权重随价格自然漂移）
        * 因此 w 是"买入那一刻的分配比例"，不是"每次都调整到的目标权重"

    两种模式
    --------
    "equal_full"（默认，与研究一致）：
        w_i = 1/N，权重之和 = 1（满仓）。不足 10 只时每只权重更大。
        若某只股票买入失败（涨停/停牌），对应资金留作现金——这是回测引擎的事。
    "equal_slot"：
        w_i = 1/max_positions，权重之和 = N/10，缺口在信号层就留现金。

    参数
    ----
    targets : 目标持仓代码列表
    config  : 策略参数

    返回
    ----
    {股票代码: 权重}
    """
    cfg = config or StrategyConfig()
    n_targets = len(targets)
    if n_targets == 0:
        return {}

    if cfg.weight_mode == "equal_slot":
        weight = 1.0 / cfg.max_positions
        return {str(s): weight for s in targets}

    weight = 1.0 / n_targets
    return {str(s): weight for s in targets}


def _lookup(df: pd.DataFrame, date, symbol) -> float:
    """从矩阵里安全地取一个值，取不到就返回 NaN（绝不抛异常打断整个回测）。"""
    try:
        value = df.at[date, symbol]
    except KeyError:
        return np.nan
    return float(value) if pd.notna(value) else np.nan


def _make_signal_row(
    date,
    symbol_key: str,
    symbol_label,
    factors: Dict[str, pd.DataFrame],
    action: str,
    target_weight: float,
    trade_weight: float,
    reason: str,
) -> dict:
    """组装一行信号。

    参数说明：
        symbol_key   : 字符串形式的代码，用于在因子矩阵里查值（内部统一键）
        symbol_label : 原始代码（可能是 int，也可能是 "000001.SZ" 这种字符串），
                       原样输出，保证与 B 成员传入的 close.columns 完全一致
    """
    return {
        "signal_date": date,
        "symbol": symbol_label,
        "rs250_skip20": _lookup(factors["rs250_skip20"], date, symbol_label),
        "rev20": _lookup(factors["rev20"], date, symbol_label),
        "rank_momentum": _lookup(factors["rank_momentum"], date, symbol_label),
        "rank_reversal": _lookup(factors["rank_reversal"], date, symbol_label),
        "score": _lookup(factors["score"], date, symbol_label),
        "rank": _lookup(factors["rank"], date, symbol_label),
        "action": action,
        "target_weight": target_weight,
        "trade_weight": trade_weight,
        "reason": reason,
    }


def generate_signals(
    market: MarketData,
    config: Optional[StrategyConfig] = None,
    start: Optional[str | pd.Timestamp] = None,
    end: Optional[str | pd.Timestamp] = None,
    initial_holdings: Optional[Iterable[str]] = None,
    holdings_by_date: Optional[Mapping[pd.Timestamp, Iterable[str]]] = None,
    factors: Optional[Dict[str, pd.DataFrame]] = None,
) -> pd.DataFrame:
    """生成交易信号（主入口）。

    这是 A 成员对外最重要的函数：给定行情与成分股，输出所有调仓日的交易信号。

    两种运行模式
    ------------
    1) 信号模式（默认，holdings_by_date 传 None）
       策略内部按"假设所有委托都成交"来推进持仓状态。
       适用于"先一次性跑出全部信号，再交给回测引擎模拟成交"的两段式流程。

    2) 实际持仓模式（holdings_by_date 传入一个 dict，哪怕是空 dict）
       每个调仓日由回测引擎把**实际持仓**传回来（因为涨停买不进、停牌卖不出，
       实际持仓会与目标组合不同）。此时策略以实际持仓为准重新决策。
       必须覆盖所有调仓日，否则说明引擎漏传了状态，会直接报错——
       绝不能在缺少反馈的情况下假装买入成功。

       **注意判断用的是 `is not None` 而不是真假判断**：
       传入空字典 {} 表示"我要用实际持仓模式，但一条记录都没给"，
       这种情况会触发"覆盖不全"的报错，而不是被静默当成信号模式。

    关于未来函数
    ------------
    本函数只使用 signal_date 当天及之前的数据（因子全部由 shift 向历史取值），
    不使用下一交易日的开盘价，也不判断涨跌停/停牌成交情况。

    参数
    ----
    market            : MarketData
    config            : StrategyConfig。若不是正式配置，会发出 RuntimeWarning
    start / end       : 信号区间（含端点）。注意：只用于截取调仓日，不改变调仓锚点
    initial_holdings  : 区间开始前已经持有的股票（用于"接着跑"）
    holdings_by_date  : {调仓日: 实际持仓集合}，启用实际持仓模式
    factors           : 可选，直接传入已算好的因子面板（prepare_factors 的返回值）。
                        做分段回测时传入它可以避免把 1843 天因子重复计算 N 遍。
                        不传则内部自行计算。

    返回
    ----
    DataFrame，列见 SIGNAL_COLUMNS。
    同一调仓日内的行顺序固定为：SELL → BUY → HOLD（见 ACTION_PRIORITY）。
    """
    cfg = config or StrategyConfig()

    # 非正式参数要明确提示，避免"用实验参数跑出结果却当成正式结论"
    if not cfg.is_official:
        warnings.warn(
            "当前使用的不是正式策略参数（偏离项："
            + "、".join(cfg.deviations_from_official.keys())
            + "），本次结果不能作为正式策略结论。",
            RuntimeWarning, stacklevel=2,
        )

    # 区间方向校验（P1 修复）：start 晚于 end 时直接报错，
    # 否则会静默返回一张空表，被误认为"策略没有信号"。
    start_ts = pd.Timestamp(start) if start is not None else None
    end_ts = pd.Timestamp(end) if end is not None else None
    if start_ts is not None and end_ts is not None and start_ts > end_ts:
        raise ValueError(f"start({start_ts.date()}) 不能晚于 end({end_ts.date()})")

    # 广度仓位模块没有接入主策略。如果有人把这个开关打开，要立刻告诉他，
    # 而不是静默地什么都不做（那会让使用者以为策略包含了仓位控制）。
    if cfg.enable_breadth_overlay:
        raise NotImplementedError(
            "enable_breadth_overlay 只是一个标记位，主策略并未接入市场广度仓位控制。"
            "如需使用，请显式创建 MarketBreadthOverlay 并对目标权重调用 apply()。"
        )

    # ---------- 因子面板：可复用外部传入的，避免分段回测重复计算 ----------
    if factors is None:
        factors = prepare_factors(market, cfg)
    else:
        required_keys = {"eligible", "score", "rank", "rs250_skip20", "rev20"}
        missing_keys = required_keys - set(factors.keys())
        if missing_keys:
            raise ValueError(
                f"传入的 factors 缺少必要的键：{sorted(missing_keys)}。"
                "请直接使用 prepare_factors() 的返回值，不要自行拼装。"
            )

    eligible = factors["eligible"]
    score = factors["score"]
    rank = factors["rank"]

    rebalance_dates = get_rebalance_dates(
        market.calendar, eligible, cfg, start=start, end=end
    )
    if not rebalance_dates:
        warnings.warn(
            "区间内没有可调仓的日期（有效股票池始终为空）。",
            RuntimeWarning, stacklevel=2,
        )
        return pd.DataFrame(columns=SIGNAL_COLUMNS)

    # ---------- 处理外部传入的实际持仓 ----------
    # 关键点（本轮 P0-1 修复）：
    #   判断条件必须是 `is not None`，不能写成 `if holdings_by_date:`。
    #   因为空字典 {} 在 Python 里是"假"，会被跳过，于是策略悄悄退回信号模式、
    #   假设所有委托都成交——这正好是我们要禁止的行为。
    #   改成 `is not None` 后，空字典会走到下面的覆盖度检查并报错。
    override_holdings: Dict[pd.Timestamp, Set[str]] = {}
    if holdings_by_date is not None:
        for key, value in holdings_by_date.items():
            override_holdings[pd.Timestamp(key)] = {str(s) for s in value}

        # 覆盖度检查：每个调仓日都必须有实际持仓记录
        missing = [d for d in rebalance_dates if d not in override_holdings]
        if missing:
            raise ValueError(
                "启用实际持仓模式（holdings_by_date）时，必须为每一个调仓日提供实际持仓，"
                f"但本次传入 {len(override_holdings)} 条记录，"
                f"有 {len(missing)} 个调仓日缺失，首个缺失的是 {missing[0].date()}。"
                "缺少反馈意味着无法判断买入/卖出是否成交，策略不会假装成功。"
                "（提示：若某个调仓日确实没有任何持仓，请写成 {该日期: set()}）"
            )

        # 多传的日期（不在本次调仓日集合内）不会生效，但要提醒一下，
        # 避免 C 把交易日误当成调仓日传入却毫无感知。
        extra_keys = sorted(d for d in override_holdings if d not in rebalance_dates)
        if extra_keys:
            warnings.warn(
                f"holdings_by_date 中有 {len(extra_keys)} 个日期不是本次的调仓日，"
                f"这些记录不会生效（首个：{extra_keys[0].date()}）。"
                "请确认传入的是调仓日而不是普通交易日。",
                RuntimeWarning, stacklevel=2,
            )

    holdings: Set[str] = {str(s) for s in (initial_holdings or [])}
    rows: List[dict] = []

    # 股票代码可能不是字符串（例如 B 成员传进来的是整数代码 600000）。
    # 为了让"持仓匹配""排名查找"等逻辑不依赖代码类型，内部统一用字符串键；
    # 输出时再换回原始标签，保证与 close.columns 完全一致。
    label_by_key: Dict[str, object] = {str(c): c for c in market.close.columns}

    for date in rebalance_dates:
        # 实际持仓模式下，以回测引擎反馈的持仓为准
        if date in override_holdings:
            holdings = set(override_holdings[date])

        # 把当天三行数据的索引统一转成字符串键，后续所有比较都在字符串层面进行
        eligible_row = eligible.loc[date].copy()
        eligible_row.index = [str(x) for x in eligible_row.index]
        rank_row = rank.loc[date].copy()
        rank_row.index = [str(x) for x in rank_row.index]
        membership_row = market.membership.loc[date].copy()
        membership_row.index = [str(x) for x in membership_row.index]

        # 核心决策：谁是目标持仓、买什么、卖什么
        targets, buys, sells = select_target_stocks(
            date, eligible_row, rank_row, membership_row, holdings, cfg
        )
        weights = generate_target_weights(targets, cfg)

        buy_set = {s for s, _ in buys}
        sell_reason_map = {s: r for s, r in sells}

        # ---------- 输出目标持仓行（BUY / HOLD） ----------
        for symbol_key in targets:
            symbol_label = label_by_key.get(symbol_key, symbol_key)
            is_new_buy = symbol_key in buy_set
            action = ACTION_BUY if is_new_buy else ACTION_HOLD
            if is_new_buy:
                reason = REASON_BUY
            elif pd.isna(rank_row.get(symbol_key, np.nan)):
                reason = REASON_HOLD_NOT_EVALUABLE
            else:
                reason = REASON_HOLD

            target_weight = weights.get(symbol_key, 0.0)
            # trade_weight 的含义：
            #   BUY  → 需要买入到该权重（= 1/N）
            #   HOLD → NaN，表示【不交易】，权重随价格漂移（与研究回测一致）
            # 这样 C 成员就不用猜 HOLD 到底要不要再平衡。
            trade_weight = target_weight if is_new_buy else np.nan

            rows.append(_make_signal_row(
                date, symbol_key, symbol_label, factors, action,
                target_weight, trade_weight, reason,
            ))

        # ---------- 输出卖出意图行（SELL） ----------
        for symbol_key, reason in sell_reason_map.items():
            symbol_label = label_by_key.get(symbol_key, symbol_key)
            rows.append(_make_signal_row(
                date, symbol_key, symbol_label, factors, ACTION_SELL,
                target_weight=0.0, trade_weight=0.0, reason=reason,
            ))

        # 推进内部持仓状态（实际持仓模式下，下个调仓日会被覆盖）
        holdings = set(targets)

    signals = pd.DataFrame(rows, columns=SIGNAL_COLUMNS)
    if len(signals):
        signals["signal_date"] = pd.to_datetime(signals["signal_date"])

        # ------------------------------------------------------------------
        # 排序（本轮 P0-2 修复）
        #
        # 旧写法直接按 action 字符串排序，字典序是 "BUY" < "HOLD" < "SELL"，
        # 结果 SELL 被排到最后，与接口文档要求的"先卖后买"正好相反。
        #
        # 现在改成按显式的动作优先级排序：
        #   SELL(0) → BUY(1) → HOLD(2)
        # 这样 C 成员按顺序执行即可：先卖出拿到现金，再买入，最后 HOLD 不动。
        #
        # 另外股票代码可能是整数也可能是字符串，直接排序在混合类型下结果不稳定，
        # 所以额外建一个"字符串键"临时列来兜底比较。
        # ------------------------------------------------------------------
        signals["_action_priority"] = signals["action"].map(ACTION_PRIORITY)
        signals["_symbol_key"] = signals["symbol"].map(str)

        signals = signals.sort_values(
            ["signal_date", "_action_priority", "rank", "_symbol_key"],
            kind="mergesort",           # 稳定排序，保证同样输入得到同样输出
        ).reset_index(drop=True)

        # 排完序把两个临时列删掉，对外输出的列严格等于 SIGNAL_COLUMNS
        signals = signals[SIGNAL_COLUMNS]

    return signals


# ======================================================================
# 第十一部分：市场广度实验模块（可选，主策略默认不启用）
# ======================================================================
class MarketBreadthOverlay:
    """市场广度仓位调节——**独立实验模块**，不是主策略的一部分。

    定位说明（必须读）
    ------------------
    * 主策略（generate_signals）**不包含**任何广度仓位控制。
    * 研究结论：市场广度对未来收益没有正向预测能力（5 日 Spearman 相关为负），
      它唯一的作用是**降低回撤**，代价是牺牲收益，夏普基本不变。
    * 因此它只作为实验接口保留，需要的人显式调用，不影响主策略默认结果。

    广度定义（取自 MARKET_RISK_BUDGET.md）
    -------------------------------------
        B(t) = 当日沪深300成分股中「收盘价 > MA20」的比例
        仓位映射 100%/70%/50%：
            B ≥ 0.60             → 100%
            0.40 ≤ B < 0.60      → 70%
            B < 0.40             → 50%

    分母的正确算法（本次修复）
    ------------------------
    分母只统计「属于沪深300 **且** MA20 有效 **且** 当日有收盘价」的股票。
    如果一只股票上市不足 20 天、MA20 还是 NaN，它**不能**进入分母——
    否则会把"算不出均线"当成"在均线下方"，人为压低广度读数。
    """

    def __init__(
        self,
        config: Optional[StrategyConfig] = None,
        breadth_high: float = 0.60,
        breadth_mid: float = 0.40,
        exposure_strong: float = 1.00,
        exposure_mid: float = 0.70,
        exposure_weak: float = 0.50,
        ma_window: int = 20,
    ) -> None:
        if not (0 < breadth_mid < breadth_high < 1):
            raise ValueError("需满足 0 < breadth_mid < breadth_high < 1")
        if not (0 <= exposure_weak <= exposure_mid <= exposure_strong <= 1):
            raise ValueError("仓位系数需满足 0 ≤ 弱 ≤ 中 ≤ 强 ≤ 1")
        self.config = config or StrategyConfig()
        self.breadth_high = breadth_high
        self.breadth_mid = breadth_mid
        self.exposure_strong = exposure_strong
        self.exposure_mid = exposure_mid
        self.exposure_weak = exposure_weak
        self.ma_window = ma_window

    def compute_breadth(self, market: MarketData) -> pd.Series:
        """计算每日市场广度 B(t)。

        分子 = 成分股中「收盘价 > MA20」的股票数
        分母 = 成分股中「MA20 有效 且 当日收盘价有效」的股票数
               （停牌股、上市不足 20 天的股票都不计入分母）
        """
        close = market.close
        membership_bool = _as_bool_membership(market.membership)
        ma = close.rolling(self.ma_window, min_periods=self.ma_window).mean()

        # 当日有有效价格（停牌为 NaN）
        has_price = close.notna() & (close > 0)
        # MA20 必须算得出来（上市不足 20 天时是 NaN）
        has_ma = ma.notna()
        # 进入分母的条件：成分股 & 有价格 & 有均线
        countable = membership_bool & has_price & has_ma
        above_ma = countable & (close > ma)

        denominator = countable.sum(axis=1).replace(0, np.nan)
        numerator = above_ma.sum(axis=1)
        return (numerator / denominator).astype("float64")

    def exposure_for(self, breadth_value: float) -> float:
        """根据广度读数返回总仓位系数。"""
        if not np.isfinite(breadth_value):
            return self.exposure_mid
        if breadth_value >= self.breadth_high:
            return self.exposure_strong
        if breadth_value >= self.breadth_mid:
            return self.exposure_mid
        return self.exposure_weak

    def apply(
        self,
        target_weights: Mapping[str, float],
        breadth_value: float,
    ) -> Dict[str, float]:
        """把目标权重整体缩放，剩余部分视为现金。"""
        exposure = self.exposure_for(breadth_value)
        return {str(s): float(w) * exposure for s, w in target_weights.items()}
