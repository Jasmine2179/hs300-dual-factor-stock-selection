# -*- coding: utf-8 -*-
"""D 成员交付：metrics.py —— 绩效指标计算模块 v1.0.0

职责边界（与 A/B/C 的接口契约对齐）：
    - C 的 backtest.py 只提供原始净值（BacktestResult.equity_curve["nav"]），
      【所有指标计算都在本模块】，C 不重复算指标；
    - 基准（沪深300）来自 B 的 MarketData.index_close，本模块负责归一化与对比；
    - E 的 main.py / 技术报告直接消费本模块的 compute_metrics / compare_table /
      split_in_out_sample / trade_statistics 的输出。

设计口径（技术报告与答辩需要说明的决策）：
    1. 年化因子默认 252 个交易日（A 股惯例）；
    2. 夏普比率 = (年化收益率 − 无风险利率) / 年化波动率，无风险利率默认 0
       （课程级简化，报告中如实声明即可调整 rf_annual 参数）；
    3. 最大回撤返回【负数】（例如 -0.25 表示 -25%），并附带峰/谷/修复日期；
    4. 超额收益 = 策略指标 − 基准指标（算术差），另附几何超额（nav/bench − 1）；
    5. 样本内/样本外：按 split_date 把净值切段，每段【重新归一化到 1.0】后独立计算，
       这是标准的样本外检验口径；
    6. 拒单率统计按 C 的 BACKTEST_INTERFACE §7 第 5 条：排除 no_trade_weight
       （HOLD 不交易是正确行为，不是异常拒单）。

用法示例：
    >>> from metrics import compare_table, split_in_out_sample
    >>> table = compare_table(nav, bench_nav)          # 指标对比表
    >>> parts  = split_in_out_sample(nav, bench_nav, split_date)

运行测试：
    python -m pytest tests/test_metrics.py -v
"""

from __future__ import annotations

import math
from collections import OrderedDict
from typing import Mapping, Optional

import numpy as np
import pandas as pd

__all__ = [
    "METRICS_VERSION",
    "TRADING_DAYS_PER_YEAR",
    "validate_nav",
    "daily_returns",
    "normalize_to_one",
    "cumulative_return",
    "annualized_return",
    "annualized_volatility",
    "max_drawdown",
    "max_drawdown_detail",
    "sharpe_ratio",
    "compute_metrics",
    "excess_vs_benchmark",
    "compare_table",
    "split_in_out_sample",
    "trade_statistics",
]

METRICS_VERSION = "1.0.0"
TRADING_DAYS_PER_YEAR = 252


# ======================================================================
# 校验与基础工具
# ======================================================================
def validate_nav(nav: pd.Series, name: str = "nav") -> pd.Series:
    """校验净值序列的合法性，非法输入直接报错（与 A/B/C 的防御式风格一致）。

    输入：
        nav  : pd.Series，index=交易日（datetime），值=净值（正数）
        name : 报错时显示的名称
    输出：
        校验通过的原 Series（index 排序后返回）
    异常：
        TypeError / ValueError —— 非法输入（NaN、非正数、空序列等）
    """
    if not isinstance(nav, (pd.Series,)):
        raise TypeError(f"{name} 必须是 pd.Series，收到 {type(nav).__name__}")
    if len(nav) == 0:
        raise ValueError(f"{name} 是空序列，无法计算指标")
    nav = nav.sort_index()
    if not isinstance(nav.index, pd.DatetimeIndex):
        raise ValueError(f"{name} 的索引必须是 DatetimeIndex（交易日）")
    if nav.index.has_duplicates:
        raise ValueError(f"{name} 的索引存在重复日期")
    values = nav.to_numpy(dtype=float)
    if np.isnan(values).any():
        first = nav.index[np.isnan(values)][0]
        raise ValueError(f"{name} 含 NaN，首个缺失日期 {first.date()}；净值必须覆盖全部交易日且无缺失")
    if np.isinf(values).any():
        raise ValueError(f"{name} 含 inf")
    if (values <= 0).any():
        bad = nav[nav <= 0].index[0]
        raise ValueError(f"{name} 含非正数（首个在 {bad.date()}）；净值必须恒为正")
    return nav


def daily_returns(nav: pd.Series) -> pd.Series:
    """计算日收益率序列。

    输入：
        nav : 已通过 validate_nav 的净值序列
    输出：
        pd.Series —— 日收益率（首日无收益率，已丢弃），长度 = len(nav) − 1
    """
    nav = validate_nav(nav)
    return nav.pct_change().dropna()


def normalize_to_one(prices: pd.Series) -> pd.Series:
    """把任意价格/净值序列归一化到首日 = 1.0（作业要求的基准对比口径）。

    输入：
        prices : pd.Series —— 例如 B 提供的沪深300指数收盘价 index_close
    输出：
        pd.Series —— 首日为 1.0 的归一化序列
    """
    prices = validate_nav(prices, "prices")
    base = float(prices.iloc[0])
    if base == 0:
        raise ValueError("prices 首日为 0，无法归一化")
    return prices / base


# ======================================================================
# 四大核心指标（作业硬性要求）
# ======================================================================
def cumulative_return(nav: pd.Series) -> float:
    """累计收益率 = 期末净值 / 期初净值 − 1。

    输入：
        nav : 净值序列（首日可任意，比值口径）
    输出：
        float —— 例如 0.1758 表示 +17.58%
    """
    nav = validate_nav(nav)
    return float(nav.iloc[-1] / nav.iloc[0] - 1.0)


def annualized_return(nav: pd.Series,
                      periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """年化收益率（几何年化）= (期末/期初)^(每年交易日数/交易日总数) − 1。

    输入：
        nav              : 净值序列
        periods_per_year : 每年的观测期数，默认 252（日频）
    输出：
        float —— 例如 0.0812 表示年化 +8.12%
    """
    nav = validate_nav(nav)
    n = len(nav) - 1                       # 收益期数（不是行数）
    if n <= 0:
        raise ValueError("净值至少需要 2 个交易日才能年化")
    total = float(nav.iloc[-1] / nav.iloc[0])
    if total <= 0:
        raise ValueError("累计净值非正，无法年化")
    return float(total ** (periods_per_year / n) - 1.0)


def annualized_volatility(nav: pd.Series,
                          periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """年化波动率 = 日收益率标准差 × sqrt(每年交易日数)。

    输入：
        nav : 净值序列
    输出：
        float —— 例如 0.1534 表示年化波动 15.34%
    """
    rets = daily_returns(nav)
    if len(rets) < 2:
        # 不足 3 个交易日无法估计样本标准差 → 返回 NaN（短段样本指标降级，不报错）
        return float("nan")
    return float(rets.std(ddof=1) * math.sqrt(periods_per_year))


def max_drawdown(nav: pd.Series) -> float:
    """最大回撤 = max(1 − 净值/历史最高净值)，返回【负数】。

    输入：
        nav : 净值序列
    输出：
        float —— 例如 -0.25 表示最大回撤 25%；无回撤时返回 0.0
    """
    return max_drawdown_detail(nav)["max_drawdown"]


def max_drawdown_detail(nav: pd.Series) -> dict:
    """最大回撤及其发生区间（峰日 / 谷日 / 修复日），供报告叙述使用。

    输入：
        nav : 净值序列
    输出：
        dict，键：
            max_drawdown   float  负数（-0.25 = 回撤 25%）
            peak_date      Timestamp  净值最高的那天（回撤起点）
            trough_date    Timestamp  回撤最低点
            recovery_date  Timestamp | None  净值修复回峰值的日期（未修复为 None）
    """
    nav = validate_nav(nav)
    running_max = nav.cummax()
    drawdown = nav / running_max - 1.0      # 逐日回撤（≤0）
    trough = drawdown.idxmin()
    mdd = float(drawdown.loc[trough])
    peak = nav.loc[:trough].idxmax()
    after = nav.loc[trough:]
    recovered = after[after >= nav.loc[peak]]
    recovery = recovered.index[0] if len(recovered) else None
    return {
        "max_drawdown": mdd,
        "peak_date": peak,
        "trough_date": trough,
        "recovery_date": recovery,
    }


def sharpe_ratio(nav: pd.Series,
                 rf_annual: float = 0.0,
                 periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """夏普比率 = (年化收益率 − 无风险年利率) / 年化波动率。

    输入：
        nav              : 净值序列
        rf_annual        : 无风险年利率（默认 0.0，课程级简化）
        periods_per_year : 每年观测期数，默认 252
    输出：
        float —— 波动率为 0（如全程无交易的现金曲线）时返回 nan 并注释原因
    """
    vol = annualized_volatility(nav, periods_per_year)
    if vol == 0 or math.isnan(vol):
        return float("nan")
    ann = annualized_return(nav, periods_per_year)
    return float((ann - rf_annual) / vol)


# ======================================================================
# 汇总与基准对比
# ======================================================================
def compute_metrics(nav: pd.Series,
                    name: str = "策略",
                    rf_annual: float = 0.0,
                    periods_per_year: int = TRADING_DAYS_PER_YEAR) -> "OrderedDict[str, float]":
    """一键计算四大指标 + 波动率的汇总字典（技术报告指标表的数据来源）。

    输入：
        nav              : 净值序列
        name             : 显示名称（如 "策略" / "沪深300"）
        rf_annual        : 无风险年利率（默认 0）
        periods_per_year : 每年观测期数（默认 252）
    输出：
        OrderedDict，键（按顺序）：
            累计收益率 / 年化收益率 / 年化波动率 / 最大回撤 / 夏普比率 / 交易日数
    """
    detail = max_drawdown_detail(nav)
    return OrderedDict([
        ("累计收益率", cumulative_return(nav)),
        ("年化收益率", annualized_return(nav, periods_per_year)),
        ("年化波动率", annualized_volatility(nav, periods_per_year)),
        ("最大回撤", detail["max_drawdown"]),
        ("夏普比率", sharpe_ratio(nav, rf_annual, periods_per_year)),
        ("交易日数", int(len(nav))),
    ])


def excess_vs_benchmark(nav: pd.Series,
                        bench_nav: pd.Series) -> "OrderedDict[str, float]":
    """策略相对基准的超额收益（作业要求：记录超额及差异来源）。

    输入：
        nav      : 策略净值（首日 = 1.0 或任意正数）
        bench_nav: 基准净值（已与策略对齐到同一批交易日，可用 normalize_to_one 处理）
    输出：
        OrderedDict：
            累计超额收益   = 策略累计收益 − 基准累计收益（算术差）
            年化超额收益   = 策略年化 − 基准年化（算术差）
            几何超额倍数   = (策略期末/基准期末) − 1（1 元投入的相对倍数）
    说明：
        指标表与答辩口径采用【算术差】；几何倍数只作辅助展示。
        两序列日期不对齐时会先按交集对齐（并要求重叠 ≥ 2 天）。
    """
    nav = validate_nav(nav, "nav")
    bench = validate_nav(bench_nav, "bench_nav")
    joined = pd.concat([nav.rename("s"), bench.rename("b")], axis=1,
                       join="inner").dropna()
    if len(joined) < 2:
        raise ValueError("策略与基准的重叠交易日不足 2 天，无法计算超额")
    s_cum = cumulative_return(joined["s"])
    b_cum = cumulative_return(joined["b"])
    s_ann = annualized_return(joined["s"])
    b_ann = annualized_return(joined["b"])
    geo = float(joined["s"].iloc[-1] / joined["b"].iloc[-1] - 1.0)
    return OrderedDict([
        ("累计超额收益", s_cum - b_cum),
        ("年化超额收益", s_ann - b_ann),
        ("几何超额倍数", geo),
    ])


def compare_table(nav: pd.Series,
                  bench_nav: pd.Series,
                  name: str = "策略",
                  bench_name: str = "基准（沪深300）",
                  rf_annual: float = 0.0) -> pd.DataFrame:
    """生成【策略 vs 基准】指标对比表（技术报告与 PPT 直接可用）。

    输入：
        nav / bench_nav : 两个净值序列（基准请先用 normalize_to_one 归一化）
        name / bench_name : 表头显示名
        rf_annual : 无风险年利率
    输出：
        pd.DataFrame —— index=指标名，列=[name, bench_name, 超额(算术差)]
        已含四大指标 + 年化波动率；可直接 .to_markdown() / .to_csv() 落盘
    """
    strat = compute_metrics(nav, name, rf_annual)
    bench = compute_metrics(bench_nav, bench_name, rf_annual)
    excess = excess_vs_benchmark(nav, bench_nav)
    # 超额算术差只对"收益率类"指标有定义（波动率/回撤/夏普不直接相减）
    excess_map = {
        "累计收益率": excess["累计超额收益"],
        "年化收益率": excess["年化超额收益"],
    }
    rows = []
    for key in ["累计收益率", "年化收益率", "年化波动率", "最大回撤", "夏普比率"]:
        ex = excess_map.get(key, "")
        rows.append({name: strat[key], bench_name: bench[key], "超额（策略−基准）": ex})
    table = pd.DataFrame(rows, index=[
        "累计收益率", "年化收益率", "年化波动率", "最大回撤", "夏普比率"])
    return table


# ======================================================================
# 样本内 / 样本外
# ======================================================================
def split_in_out_sample(nav: pd.Series,
                        bench_nav: pd.Series,
                        split_date) -> dict:
    """按 split_date 把回测切成样本内 / 样本外两段，分别独立计算指标。

    口径说明（报告中必须写明）：
        每段净值【重新归一化到 1.0】再计算——即样本外段衡量的是
        "从 split_date 起投入 1 元" 的表现，这是标准的样本外检验方式。

    输入：
        nav / bench_nav : 策略与基准净值（同一天 index，可先按交集对齐）
        split_date      : 分割日（该日属于样本内最后一日；
                          样本外从 split_date 之后第一个交易日开始）
    输出：
        dict：
            "in_sample"      : dict（含 nav/bench 的 compute_metrics 与超额）
            "out_of_sample"  : 同上
            "split_date"     : 实际使用的分割日
            "in_days"/"out_days" : 两段交易日数
    异常：
        任一段不足 2 个交易日报 ValueError（无法年化）。
    """
    nav = validate_nav(nav, "nav")
    bench = validate_nav(bench_nav, "bench_nav")
    split_date = pd.Timestamp(split_date)
    if split_date not in nav.index:
        # 找到 <= split_date 的最后一个交易日
        prior = nav.index[nav.index <= split_date]
        if len(prior) == 0:
            raise ValueError(f"split_date {split_date.date()} 早于净值首日")
        split_date = prior[-1]

    in_nav = nav.loc[:split_date]
    out_nav = nav.loc[split_date:].iloc[1:]        # 样本外不含分割日
    in_b = bench.loc[:split_date]
    out_b = bench.loc[split_date:].iloc[1:]

    if len(in_nav) < 2 or len(out_nav) < 2:
        raise ValueError(
            f"样本内 {len(in_nav)} 天 / 样本外 {len(out_nav)} 天，"
            "每段至少需要 2 个交易日才能计算年化指标，请调整 split_date")

    def _part(s_nav: pd.Series, b_nav: pd.Series) -> dict:
        s = normalize_to_one(s_nav)
        b = normalize_to_one(b_nav)
        return {
            "策略": compute_metrics(s, "策略"),
            "基准": compute_metrics(b, "基准"),
            "超额": dict(excess_vs_benchmark(s, b)),
        }

    return {
        "in_sample": _part(in_nav, in_b),
        "out_of_sample": _part(out_nav, out_b),
        "split_date": split_date,
        "in_days": int(len(in_nav)),
        "out_days": int(len(out_nav)),
    }


# ======================================================================
# 交易与拒单统计（分析辅助，供技术报告"差异来源"部分使用）
# ======================================================================
def trade_statistics(trades: Optional[pd.DataFrame] = None,
                     rejected: Optional[pd.DataFrame] = None,
                     initial_capital: float = float("nan")) -> "OrderedDict[str, float]":
    """统计成交/费用/拒单概况（C 的 BacktestResult.trades / rejected 直接可传）。

    输入：
        trades   : 成交记录 DataFrame（14 列，见 C 的 TRADE_COLUMNS），可为 None
        rejected : 拒单记录 DataFrame，可为 None
        initial_capital : 初始资金（可选，用于计算费用占比）
    输出：
        OrderedDict：
            成交笔数 / 买入笔数 / 卖出笔数
            总佣金 / 总印花税 / 总过户费 / 费用合计
            费用占初始资金比（若提供 initial_capital）
            拒单笔数（异常）/ 拒单率（异常口径）/ 拒单原因分布
        ★ 拒单率已按 C 的契约排除 no_trade_weight（HOLD 不交易属正常行为）
    """
    out: "OrderedDict[str, object]" = OrderedDict()
    if trades is not None and len(trades) > 0:
        filled = trades[trades["status"] == "FILLED"]
        out["成交笔数"] = int(len(filled))
        out["买入笔数"] = int((filled["side"] == "BUY").sum())
        out["卖出笔数"] = int((filled["side"] == "SELL").sum())
        comm = float(filled["commission"].sum())
        stamp = float(filled["stamp_tax"].sum())
        transfer = float(filled["transfer_fee"].sum())
        out["总佣金"] = comm
        out["总印花税"] = stamp
        out["总过户费"] = transfer
        total_fee = comm + stamp + transfer
        out["费用合计"] = total_fee
        if not math.isnan(initial_capital) and initial_capital > 0:
            out["费用占初始资金比"] = total_fee / initial_capital
    if rejected is not None and len(rejected) > 0:
        abnormal = rejected[rejected["reject_reason"] != "no_trade_weight"]
        out["拒单笔数（异常口径）"] = int(len(abnormal))
        denom = len(abnormal) + out.get("成交笔数", 0)
        out["拒单率（异常口径）"] = (
            len(abnormal) / denom if denom > 0 else float("nan"))
        counts = abnormal["reject_reason"].value_counts().to_dict()
        out["拒单原因分布"] = {k: int(v) for k, v in counts.items()}
    return out


# ======================================================================
# 参数敏感性分析助手（D 的独立职责，正式参数被 A 锁定，实验须用 experimental）
# ======================================================================
def param_sensitivity(run_one, param_grid: Mapping[str, list],
                      metric_fn=annualized_return) -> pd.DataFrame:
    """参数敏感性分析：对每组实验参数跑一次回测并汇总指定指标。

    输入：
        run_one    : callable(config) -> pd.Series(净值)。
                     调用方负责在 run_one 内构造 StrategyConfig.experimental(...)
                     并执行 C 的 run_backtest（本模块不 import 回测引擎，保持解耦）
        param_grid : dict{参数名: [取值列表]}，多参数时做笛卡尔积
        metric_fn  : 净值 -> float 的指标函数（默认年化收益率）
    输出：
        pd.DataFrame —— 每行一组参数取值 + 对应指标值
    示例：
        grid = {"score_weight_momentum": [0.6, 0.7, 0.8, 0.9]}
        df = param_sensitivity(lambda cfg: run_backtest(market, exec).equity_curve["nav"],
                               grid)
    """
    from itertools import product
    names = list(param_grid.keys())
    rows = []
    for combo in product(*[param_grid[k] for k in names]):
        kwargs = dict(zip(names, combo))
        nav = run_one(**kwargs)
        row = dict(kwargs)
        row["指标值"] = float(metric_fn(nav))
        rows.append(row)
    return pd.DataFrame(rows)
