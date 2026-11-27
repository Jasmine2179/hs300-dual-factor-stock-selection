# -*- coding: utf-8 -*-
"""B 成员数据接入模块单元测试（data_loader.py v1.0.0）。

设计原则与 A 的 test_strategy.py 一致：
    - 全部测试数据【人工构造】，可用纸笔验算；
    - 【不依赖网络】：不触发 baostock 登录（网络下载逻辑由真实数据联调验证，
      本地无法联网时同样可以完成全部数据层正确性测试）；
    - 重点覆盖：代码规范化、契约校验、as-of 成分股展开、复权口径分离、
      执行行情（涨跌停/停牌）、缓存一致性。

运行方式：
    cd B成员交付物
    python -m pytest tests/test_data_loader.py -v
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data_loader as DL  # noqa: E402
import strategy as S      # noqa: E402


# ======================================================================
# 构造人工行情的工具
# ======================================================================
def make_calendar(n_days: int = 600, start: str = "2020-01-01") -> pd.DatetimeIndex:
    """构造 n 个工作日组成的交易日历（近似真实交易日，升序唯一无时区）。"""
    return pd.bdate_range(start, periods=n_days)


def make_price_matrix(calendar: pd.DatetimeIndex,
                      symbols,
                      base_price: float = 100.0,
                      daily_rate: float = 0.0005,
                      nan_ratio: float = 0.0,
                      seed: int = 7) -> pd.DataFrame:
    """单调上涨的人工价格矩阵；nan_ratio>0 时随机打洞模拟停牌。"""
    rng = np.random.default_rng(seed)
    t = np.arange(len(calendar))
    data = {}
    for i, sym in enumerate(symbols):
        col = base_price * (1.0 + daily_rate * (i + 1)) ** t
        data[sym] = col
    df = pd.DataFrame(data, index=calendar)
    if nan_ratio > 0:
        mask = rng.random(df.shape) < nan_ratio
        df = df.mask(mask)
    return df


def make_full_data(n_days: int = 600, n_symbols: int = 6, seed: int = 7):
    """构造 _assemble_frames 需要的全部输入（含 251+ 交易日预热期）。"""
    calendar = make_calendar(n_days)
    symbols = [f"60000{i}.SH" if i % 2 == 0 else f"00000{i}.SZ" for i in range(n_symbols)]
    close_adj = make_price_matrix(calendar, symbols, nan_ratio=0.02, seed=seed)
    open_raw = close_adj * 1.005          # 开盘略高于收盘，可纸笔核对
    close_raw = close_adj / 1.10          # 人为制造复权价差，验证口径分离
    preclose = close_adj.shift(1).fillna(close_adj.iloc[0] / 1.0)
    suspended = pd.DataFrame(False, index=calendar, columns=symbols)
    suspended.iloc[350, 0] = True        # 第350天第一只"停牌"（落在回测段内）
    is_st = pd.DataFrame(False, index=calendar, columns=symbols)
    is_st.iloc[:, 1] = True               # 第二只整段"ST"
    idx_vals = make_price_matrix(calendar, ["999999.SH"]).iloc[:, 0]
    return {
        "calendar": calendar,
        "close_adj": close_adj,
        "open_raw": open_raw,
        "close_raw": close_raw,
        "preclose": preclose,
        "is_suspended": suspended,
        "is_st": is_st,
        "index_close": idx_vals,
        "meta": {"source": "synthetic"},
    }, symbols


def write_snapshots_csv(path, rows):
    """把快照长表写盘（date, symbol 两列）。"""
    pd.DataFrame(rows, columns=["date", "symbol"]).to_csv(path, index=False)


def make_config(tmp_path, calendar, **overrides) -> DL.DataLoaderConfig:
    """一个总行数≥251、预热期≥251 的合法回测配置。"""
    lo = calendar[300]            # 前 300 个交易日作预热（>251）
    hi = calendar[-1]             # 回测段 300 个交易日（>251）
    defaults = dict(
        start=str(lo.date()), end=str(hi.date()),
        cache_dir=str(tmp_path / "cache"), use_cache=False,
        snapshots_path=str(tmp_path / "snapshots.csv"))
    defaults.update(overrides)
    return DL.DataLoaderConfig(**defaults)


# ======================================================================
# 测试 D1：股票代码规范化
# ======================================================================
def test_d01_normalize_symbol_formats():
    """各种常见写法都应统一成 600000.SH 格式，且交易所推断正确。"""
    cases = {
        "600000": "600000.SH",        # 6 开头 → 上交所
        "600000.SH": "600000.SH",
        "sh.600000": "600000.SH",
        "SH600000": "600000.SH",
        "000001": "000001.SZ",        # 0 开头 → 深交所
        "sz.000001": "000001.SZ",
        "300750": "300750.SZ",        # 3 开头 → 创业板（深）
        600519: "600519.SH",          # 整数输入
    }
    for raw, expected in cases.items():
        assert DL.normalize_symbol(raw) == expected, f"{raw!r} 应规范化为 {expected}"


def test_d01b_normalize_symbol_rejects_bad_input():
    """非法代码必须报错，而不是静默通过（契约：错误尽早暴露）。"""
    for bad in ["1234", "600000.XX", "abc", "999999", "60000", None]:
        with pytest.raises(ValueError):
            DL.normalize_symbol(bad)


def test_d01c_normalize_symbols_rejects_duplicates():
    """重复代码直接报错（MarketData 契约：列不可重复）。"""
    with pytest.raises(ValueError, match="重复"):
        DL.normalize_symbols(["600000", "sh.600000"])


def test_d01d_to_baostock_code():
    assert DL.to_baostock_code("600000.SH") == "sh.600000"
    assert DL.to_baostock_code("000001") == "sz.000001"


# ======================================================================
# 测试 D2：交易日历
# ======================================================================
def test_d02_build_calendar_sorted_unique_naive():
    """日历必须升序、唯一、无时区，且只保留 [start, end] 区间。"""
    raw = ["2024-01-05", "2024-01-02", "2024-01-02", "2024-01-03", "2023-12-29"]
    cal = DL.build_calendar("2024-01-01", "2024-01-31", raw)
    assert list(cal) == [pd.Timestamp("2024-01-02"),
                         pd.Timestamp("2024-01-03"),
                         pd.Timestamp("2024-01-05")]
    assert cal.tz is None


# ======================================================================
# 测试 D3：价格矩阵契约校验
# ======================================================================
def test_d03_price_frame_rejects_zero_negative_inf():
    """价格矩阵中 0、负数、inf 都是脏数据，必须报错。"""
    cal = make_calendar(30)
    symbols = ["600000.SH"]
    base = make_price_matrix(cal, symbols)

    df0 = base.copy(); df0.iloc[5, 0] = 0.0
    with pytest.raises(ValueError, match="正数"):
        DL.validate_price_frame(df0, "close")

    dfneg = base.copy(); dfneg.iloc[6, 0] = -3.2
    with pytest.raises(ValueError, match="正数"):
        DL.validate_price_frame(dfneg, "close")

    dfinf = base.copy(); dfinf.iloc[7, 0] = np.inf
    with pytest.raises(ValueError, match="inf"):
        DL.validate_price_frame(dfinf, "close")


def test_d03b_price_frame_rejects_duplicate_columns_and_bad_index():
    """重复列、乱序索引、重复索引、带时区索引都必须报错。"""
    cal = make_calendar(30)
    df = make_price_matrix(cal, ["600000.SH", "000001.SZ"])
    dup = df.copy(); dup.columns = ["600000.SH", "600000.SH"]
    with pytest.raises(ValueError, match="重复"):
        DL.validate_price_frame(dup, "close")

    with pytest.raises(ValueError):
        DL.validate_price_frame(df.iloc[::-1], "close")        # 索引乱序
    with pytest.raises(ValueError):
        DL.validate_price_frame(pd.concat([df, df.iloc[[-1]]]), "close")  # 索引重复
    with pytest.raises(ValueError):
        DL.validate_price_frame(df.set_axis(df.index.tz_localize("UTC")), "close")  # 带时区


def test_d03c_price_frame_allows_nan_for_suspension():
    """停牌=NaN 是合法输入；NaN 不参与正数检查。"""
    cal = make_calendar(30)
    df = make_price_matrix(cal, ["600000.SH"], nan_ratio=0.3)
    out = DL.validate_price_frame(df, "close")
    assert out.isna().any().any()    # NaN 被保留，没有被填 0


def test_d03d_align_frames_pads_missing_with_nan():
    """对齐到统一 (日历×列)，缺失处补 NaN，绝不前向填充价格。"""
    cal = make_calendar(10)
    df = pd.DataFrame({"600000.SH": [10.0] * 5}, index=cal[:5])
    out = DL.align_frames({"close": df}, cal, ["600000.SH", "000001.SZ"])
    aligned = out["close"]
    assert aligned.shape == (10, 2)
    assert aligned["600000.SH"].iloc[:5].notna().all()
    assert aligned["600000.SH"].iloc[5:].isna().all()   # 缺的日期是 NaN，不是上一日的值
    assert aligned["000001.SZ"].isna().all()


# ======================================================================
# 测试 D4：成分股快照 → as-of 每日矩阵
# ======================================================================
def test_d04_snapshot_asof_expansion():
    """t 日成分股 = 日期 ≤ t 的最近一个快照；绝不用未来快照补历史。"""
    cal = make_calendar(20, start="2024-01-01")
    snapshots = pd.DataFrame({
        "date": [pd.Timestamp("2024-01-01"), pd.Timestamp("2024-01-10")],
        "symbol": ["600000.SH|000001.SZ", "600000.SH|600519.SH"],
    })
    # 拆成长表
    long_rows = []
    for _, r in snapshots.iterrows():
        for sym in r["symbol"].split("|"):
            long_rows.append((r["date"], sym))
    snap_long = pd.DataFrame(long_rows, columns=["date", "symbol"])

    columns = ["600000.SH", "000001.SZ", "600519.SH", "000002.SZ"]
    membership = DL.build_membership(snap_long, cal, columns)

    # 1/1 快照生效期：000001 在、600519 不在
    assert bool(membership.loc[cal[0], "000001.SZ"]) is True
    assert bool(membership.loc[cal[0], "600519.SH"]) is False
    # 1/10 新快照生效：600519 换入、000001 换出（在 1/10 当天起生效）
    assert bool(membership.loc[pd.Timestamp("2024-01-10"), "600519.SH"]) is True
    assert bool(membership.loc[pd.Timestamp("2024-01-10"), "000001.SZ"]) is False
    # 1/9 仍用旧快照（as-of：只能看过去）
    assert bool(membership.loc[pd.Timestamp("2024-01-09"), "000001.SZ"]) is True
    assert bool(membership.loc[pd.Timestamp("2024-01-09"), "600519.SH"]) is False
    # 快照里没出现过的股票全时段 False
    assert not membership["000002.SZ"].any()


def test_d04b_load_snapshots_csv_normalizes_and_dedups():
    """CSV 读取时代码自动规范化，重复 (date, symbol) 记录被去重。"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "snap.csv")
        write_snapshots_csv(path, [
            ("2024-01-01", "600000"), ("2024-01-01", "sh.600000"),  # 同一股重复
            ("2024-01-01", "000001"),
        ])
        snap = DL.load_snapshots_csv(path)
        assert set(snap["symbol"]) == {"600000.SH", "000001.SZ"}
        assert len(snap) == 2


def test_d04c_load_snapshots_missing_file_helpful_error():
    """文件不存在时报可操作的错误（告诉用户去哪拿数据）。"""
    with pytest.raises(FileNotFoundError, match="DATA_SOURCE"):
        DL.load_snapshots_csv("/no/such/file.csv")


def test_d04d_load_snapshots_missing_column_error():
    """缺 date/symbol 列时报错。"""
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "bad.csv")
        pd.DataFrame({"code": ["600000.SH"]}).to_csv(path, index=False)
        with pytest.raises(ValueError, match="date"):
            DL.load_snapshots_csv(path)


# ======================================================================
# 测试 D5：涨跌停价计算（C 的执行规则依赖）
# ======================================================================
def test_d05_limit_prices_main_board_10pct():
    """主板股票涨跌停 = 昨收 ±10%，四舍五入到分。"""
    cal = make_calendar(5)
    preclose = pd.DataFrame({"600000.SH": [10.00, 10.05, 9.87, 100.00, 3.33]}, index=cal)
    is_st = pd.DataFrame(False, index=cal, columns=["600000.SH"])
    up, down = DL.compute_limit_prices(preclose, is_st, cal)
    assert list(up["600000.SH"]) == [11.00, 11.06, 10.86, 110.00, 3.66]
    assert list(down["600000.SH"]) == [9.00, 9.05, 8.88, 90.00, 3.00]


def test_d05b_limit_prices_chinext_20pct_after_reform():
    """创业板 300xxx：2020-08-24 起涨跌停 ±20%，此前 ±10%。"""
    cal = pd.DatetimeIndex([pd.Timestamp("2020-08-21"),   # 改革前（周五）
                            pd.Timestamp("2020-08-24")])  # 改革首日（周一）
    preclose = pd.DataFrame({"300750.SZ": [100.0, 100.0]}, index=cal)
    is_st = pd.DataFrame(False, index=cal, columns=["300750.SZ"])
    up, down = DL.compute_limit_prices(preclose, is_st, cal)
    assert up["300750.SZ"].iloc[0] == 110.00   # ±10%
    assert up["300750.SZ"].iloc[1] == 120.00   # ±20%
    assert down["300750.SZ"].iloc[1] == 80.00


def test_d05c_limit_prices_star_market_20pct_and_st_5pct():
    """科创板 688xxx 恒为 ±20%；ST 股票（isST）为 ±5%。"""
    cal = make_calendar(3)
    preclose = pd.DataFrame({"688111.SH": [50.0] * 3, "600600.SH": [10.0] * 3}, index=cal)
    is_st = pd.DataFrame({"688111.SH": [False] * 3, "600600.SH": [True] * 3}, index=cal)
    up, _ = DL.compute_limit_prices(precose := preclose, is_st, cal)
    assert (up["688111.SH"] == 60.00).all()    # ±20%
    assert (up["600600.SH"] == 10.50).all()    # ST ±5%


# ======================================================================
# 测试 D6：完整组装流程（预热期、契约校验、口径分离、对齐）
# ======================================================================
def test_d06_assemble_full_flow(tmp_path):
    """端到端：合成数据 → 组装 → 通过 A 的 validate_input_data 契约校验。

    注意：直接调用 _assemble_frames（纯本地计算），不触发 baostock 网络下载；
    网络下载逻辑由真实数据联调验证（见 docs/DATA_SOURCE.md）。
    """
    data, symbols = make_full_data()
    cal = data["calendar"]
    with_text_snapshots(tmp_path, cal, symbols)
    config = make_config(tmp_path, cal)
    market, execution, snapshots = DL._assemble_frames(config, data)
    report = DL.sanity_report(market, execution, config, data["meta"])

    # MarketData 四项契约
    assert isinstance(market, S.MarketData)
    assert market.index_close.notna().all()
    assert (market.index_close > 0).all()
    assert market.membership.index.equals(market.calendar)
    assert list(market.membership.columns) == list(market.close.columns)
    assert not market.membership.isna().any().any()

    # 预热期完整：完整下载日历中，回测起点之前 ≥251 个交易日
    # （market.calendar 已截取为回测段，预热期在前一段，需用完整日历核对）
    full_cal = data["calendar"]
    warmup_days = (full_cal < pd.Timestamp(config.start)).sum()
    assert warmup_days >= 251

    # 执行行情与因子行情逐日逐列对齐
    for df in (execution.open, execution.close_raw, execution.preclose):
        assert df.index.equals(market.calendar)
        assert list(df.columns) == list(market.close.columns)

    # 复权口径分离：close_raw 人为设置为 close_adj/1.10，两者必须不相等
    a, b = market.close, execution.close_raw
    both = a.notna() & b.notna()
    assert not np.allclose(a[both], b[both])

    # 停牌标记被保留
    assert execution.is_suspended.any().any()

    # 自检报告可用且字段齐全
    assert report["交易日数"] == len(market.calendar)
    assert "收盘价缺失率" in report


def with_text_snapshots(tmp_path, calendar, symbols):
    """写一份覆盖回测区间的历史快照（两期，含换入换出）。"""
    path = tmp_path / "snapshots.csv"
    d1 = calendar[100].strftime("%Y-%m-%d")   # 预热期内快照1
    d2 = calendar[400].strftime("%Y-%m-%d")   # 回测段内快照2（换出一只）
    rows = [(d1, s) for s in symbols] + [(d2, s) for s in symbols[1:]]
    write_snapshots_csv(path, rows)
    return str(path)


def test_d06b_assemble_rejects_insufficient_warmup(tmp_path):
    """预热期不足 251 个交易日必须报错（因子取不到 t-250 价格）。"""
    data, symbols = make_full_data()
    cal = data["calendar"]
    with_text_snapshots(tmp_path, cal, symbols)
    config = make_config(tmp_path, cal, start=str(cal[100].date()))  # 仅100天预热
    with pytest.raises(ValueError, match="预热期不足"):
        DL._assemble_frames(config, data)


def test_d06c_assemble_rejects_nan_in_index_close(tmp_path):
    """指数收盘价缺失违反契约（A 要求 index_close 无 NaN）。"""
    data, symbols = make_full_data()
    cal = data["calendar"]
    with_text_snapshots(tmp_path, cal, symbols)
    data["index_close"] = data["index_close"].mask(data["index_close"].index == cal[400])
    config = make_config(tmp_path, cal)
    with pytest.raises(ValueError, match="指数收盘价"):
        DL._assemble_frames(config, data)


def test_d06d_membership_nan_rejected_by_strategy(tmp_path):
    """membership 含 NaN 必须报错 —— 由 A 的 validate_input_data 兜底拦截。"""
    market = S.MarketData(
        close=pd.DataFrame({"600000.SH": np.linspace(10, 11, 260)},
                           index=make_calendar(260)),
        index_close=pd.Series(np.linspace(3000, 3100, 260), index=make_calendar(260)),
        membership=pd.DataFrame({"600000.SH": [True] * 259 + [np.nan]},
                                index=make_calendar(260)),
        calendar=make_calendar(260))
    with pytest.raises(ValueError):
        S.validate_input_data(market, S.StrategyConfig.official())


# ======================================================================
# 测试 D7：缓存一致性
# ======================================================================
def test_d07_cache_round_trip(tmp_path):
    """保存后读取，日历与各张矩阵必须逐格还原（bool 矩阵不丢类型）。"""
    cal = make_calendar(15)
    symbols = ["600000.SH", "000001.SZ"]
    frames = {
        "close_adj": make_price_matrix(cal, symbols),
        "open_raw": make_price_matrix(cal, symbols, base_price=90),
        "is_suspended": pd.DataFrame(False, index=cal, columns=symbols),
        "is_st": pd.DataFrame({"600000.SH": [False] * 15, "000001.SZ": [True] * 15}, index=cal),
    }
    DL.save_cache(tmp_path, frames, cal, {"source": "synthetic"})
    got_cal, got_frames, meta = DL.load_cache(tmp_path)

    assert meta["source"] == "synthetic"
    assert got_cal.equals(cal)
    pd.testing.assert_frame_equal(got_frames["close_adj"], frames["close_adj"], check_freq=False)
    pd.testing.assert_frame_equal(got_frames["is_suspended"], frames["is_suspended"].astype(bool),
                                  check_freq=False)
    assert got_frames["is_st"].dtypes.eq("bool").all()
    assert got_frames["is_st"]["000001.SZ"].all()


def test_d07b_cache_miss_without_meta(tmp_path):
    """没有 meta.json 的目录视为缓存未命中。"""
    assert DL.load_cache(tmp_path) is None


# ======================================================================
# 测试 D8：下载起点自动前移（预热缓冲）
# ======================================================================
def test_d08_download_start_buffered():
    """下载起点应比回测起点提前约一年以上，覆盖 250 日预热。"""
    config = DL.DataLoaderConfig(start="2023-01-01", end="2024-12-31", use_cache=False)
    dl_start = pd.Timestamp(DL._download_start(config))
    buffer = pd.Timestamp("2023-01-01") - dl_start
    assert buffer.days >= 300          # 251 个交易日 ≈ 366 个自然日 + 缓冲


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
