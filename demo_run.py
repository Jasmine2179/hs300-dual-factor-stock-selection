# -*- coding: utf-8 -*-
"""C 成员演示脚本（demo_run.py）：用人工合成行情端到端跑一遍回测引擎。

目的：
    1. 展示 backtest.py 的完整调用方式（B 数据 → A 信号 → C 撮合记账）；
    2. 产出交易记录、净值曲线等样例文件，供 D/E 联调格式、检查字段；
    3. 验证执行规则真实生效：涨跌停拒单、停牌顺延、费用扣减等。

说明（如实声明）：
    沙箱无法连接 baostock，本演示使用【合成行情】（与 A/B 的测试同一做法，
    结果可用纸笔验算）。真实数据端到端联调需在本机按 B 的 DATA_SOURCE.md §6.2
    下载数据后，把 demo_run.py 中的 make_synthetic_data() 替换为
    data_loader.load_market_data() 即可，引擎代码无需任何改动。

运行方式：
    cd quant_system
    python demo_run.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import strategy as S    # noqa: E402
import backtest as BT   # noqa: E402

OUT_DIR = Path(__file__).parent / "data" / "output_c"


# ======================================================================
# 合成数据构造（轮动行情：排名周期变化 → 会产生真实的买入和卖出）
# ======================================================================
def make_synthetic_data(n_days: int = 480, n_symbols: int = 80):
    """构造可产生真实交易的合成 MarketData + ExecutionData。

    行情：每只股票按"强势 60 日 → 走弱 60 日"的轮动漂移累积，
          且各股错开 10 个交易日 → 横截面排名持续轮换，
          策略会周期性换仓（买入、卖出、缓冲保留都会出现）。
    执行：开盘价 = 昨收（无跳空）；并注入两类事件演示拒单规则：
          - 事件 1：某调仓日执行日，把策略要卖的股票全部停牌
            → 演示"卖出失败保留持仓、下一调仓日再试"；
          - 事件 2：另一调仓日执行日，让一只待买入股票开盘涨停
            → 演示"涨停买不进、资金留作现金"。
          事件标的通过两轮自适应注入确定（先跑一遍找出 SELL/BUY 名单）。
    """
    symbols = [f"S{i:02d}" for i in range(n_symbols)]
    calendar = pd.bdate_range("2020-01-01", periods=n_days)
    t = np.arange(n_days)

    # 轮动漂移：每 60 日切换一次强弱，个股错开 10 日
    frames = {}
    for i, sym in enumerate(symbols):
        drift = np.where(((t + i * 10) // 60) % 2 == 0, 0.0030, -0.0012)
        frames[sym] = 100.0 * np.cumprod(1.0 + drift)
    close = pd.DataFrame(frames, index=calendar)          # 后复权 = 不复权（合成无分红）

    index_close = pd.Series(1000.0 * (1.0 + 0.05 * np.sin(2 * np.pi * t / 120.0)),
                            index=calendar)
    membership = pd.DataFrame(True, index=calendar, columns=symbols)

    market = S.MarketData(close=close, index_close=index_close,
                          membership=membership, calendar=calendar)

    # ---- 基础执行行情 ----
    close_raw = close.copy()
    preclose = close_raw.shift(1)
    open_raw = preclose.copy()
    is_suspended = pd.DataFrame(False, index=calendar, columns=symbols)
    is_st = pd.DataFrame(False, index=calendar, columns=symbols)

    def build_exec():
        return _mk_exec(open_raw.copy(), close_raw.copy(), preclose.copy(),
                        is_suspended.copy(), is_st.copy(), calendar, symbols)

    # ---- 第一轮：无事件基线，找 SELL 名单 ----
    base = BT.run_backtest(market, build_exec(), config=BT.BacktestConfig())
    rebalance = base.rebalance_dates
    events_applied = []

    if len(rebalance) >= 2:
        exec_day_1 = calendar[calendar.searchsorted(rebalance[1]) + 1]
        sell_syms = sorted(base.trades[(base.trades["exec_date"] == exec_day_1)
                                       & (base.trades["side"] == "SELL")]["symbol"])
        if sell_syms:                                  # 事件 1：让待卖股票集体停牌
            for sym in sell_syms:
                is_suspended.loc[exec_day_1, sym] = True
            events_applied.append(("suspended", str(exec_day_1.date()), sell_syms))

    # ---- 第二轮：带事件 1 重跑，找 BUY 名单 ----
    mid = BT.run_backtest(market, build_exec(), config=BT.BacktestConfig())
    if len(rebalance) >= 3:
        exec_day_2 = calendar[calendar.searchsorted(rebalance[2]) + 1]
        buy_syms = sorted(mid.trades[(mid.trades["exec_date"] == exec_day_2)
                                     & (mid.trades["side"] == "BUY")]["symbol"])
        if buy_syms:                                   # 事件 2：一只待买股票开盘涨停
            target = buy_syms[0]
            open_raw.loc[exec_day_2, target] = round(
                preclose.loc[exec_day_2, target] * 1.10, 2)
            events_applied.append(("limit_up", str(exec_day_2.date()), [target]))

    execution = _mk_exec(open_raw.copy(), close_raw.copy(), preclose.copy(),
                         is_suspended.copy(), is_st.copy(), calendar, symbols)
    return market, execution, len(rebalance), events_applied


def _mk_exec(open_raw, close_raw, preclose, is_suspended, is_st, calendar, symbols):
    """按 B 的口径构造涨跌停价并组装 ExecutionData（SimpleNamespace 便于属性访问）。"""
    pct = pd.DataFrame(0.10, index=calendar, columns=list(symbols))
    limit_up = (preclose * (1.0 + pct)).round(2)
    limit_down = (preclose * (1.0 - pct)).round(2)
    from types import SimpleNamespace
    return SimpleNamespace(
        open=open_raw, close_raw=close_raw, preclose=preclose,
        is_suspended=is_suspended, is_st=is_st,
        limit_up=limit_up, limit_down=limit_down,
    )


# ======================================================================
# 主流程
# ======================================================================
def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    market, execution, n_rebalance, events = make_synthetic_data()
    config = BT.BacktestConfig(initial_capital=1_000_000.0)   # 默认费率：万2.5佣金、最低5元、印花税、万0.1过户费、0.1%滑点

    result = BT.run_backtest(market, execution, config=config)

    # ---- 落盘 ----
    eq = result.equity_curve.copy()
    eq.index.name = "date"
    eq.to_csv(OUT_DIR / "nav_curve.csv")                       # 净值数据（含现金/市值明细）

    result.trades.to_csv(OUT_DIR / "trade_records.csv", index=False)      # 交易记录（成交）
    result.rejected.to_csv(OUT_DIR / "rejected_orders.csv", index=False)  # 拒单记录（含原因）

    holdings_json = {str(k.date()): sorted(v) for k, v in result.holdings_history.items()}
    (OUT_DIR / "holdings_history.json").write_text(
        json.dumps(holdings_json, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = dict(result.summary)
    summary["引擎版本"] = BT.__version__
    summary["策略配置是否正式"] = S.StrategyConfig.official().is_official
    summary["估值口径"] = "成交/现金=不复权价；持仓估值=成交额入账后按后复权收盘价比率滚动"
    (OUT_DIR / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8")

    # ---- 控制台摘要 ----
    print("===== C 回测引擎演示（合成行情）=====")
    print(f"注入事件: {events}")
    print(f"净值曲线: {OUT_DIR / 'nav_curve.csv'}  ({len(eq)} 个交易日)")
    print(f"成交记录: {OUT_DIR / 'trade_records.csv'}  ({result.summary['成交笔数']} 笔)")
    print(f"拒单记录: {OUT_DIR / 'rejected_orders.csv'}  ({result.summary['拒单笔数']} 笔)")
    print(f"期末总权益: {result.summary['期末总权益']:,.2f}")
    print(f"总费用: 佣金 {result.summary['总佣金']:,.2f} + 印花税 "
          f"{result.summary['总印花税']:,.2f} + 过户费 {result.summary['总过户费']:,.2f}")
    print(f"拒单原因分布: {result.summary['拒单原因分布']}")
    if result.warnings:
        print(f"口径提示: {result.warnings}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
