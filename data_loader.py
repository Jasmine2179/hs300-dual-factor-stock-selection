# -*- coding: utf-8 -*-
"""B 成员数据接入模块（data_loader.py）v1.0.0

职责（对应小组分工表 B：数据与因子）：
    1. 下载真实历史行情（baostock 免费数据源）并缓存到本地；
    2. 清洗、复权（因子用后复权、执行用不复权）、对齐；
    3. 把沪深300成分股快照按 as-of 规则展开成"每日时点成分股矩阵"；
    4. 组装并校验符合 STRATEGY_INTERFACE.md §2 输入契约的 MarketData；
    5. 为 C（回测引擎）提供执行行情：开盘价、停牌状态、涨跌停价。

与 strategy.py（A 模块）的分工边界：
    - 本模块【不】计算任何正式策略因子：RS250_skip20 与 REV20 由 A 的
      prepare_factors() 统一计算，B 不重复实现第二套口径；
    - membership 的 as-of 展开直接复用 strategy.build_membership_from_snapshots，
      保证全组只有一套展开规则；
    - 组装完成后调用 strategy.validate_input_data() 做最终契约校验。

数据源说明与复权口径详见 docs/DATA_SOURCE.md（B 的数据及来源说明）。

运行方式：
    cd B成员交付物
    python data_loader.py --start 2018-01-01 --end 2024-12-31 --use-snapshot data/csi300_snapshots.csv
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Optional, Sequence

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------
# A 的策略模块是接口契约：复用其 MarketData、as-of 展开与最终校验
# ----------------------------------------------------------------------
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import strategy as S  # noqa: E402

__version__ = "1.0.0"

# 沪深300预热期：因子需要 t-250 的价格，即至少 251 根有效K线（与 A 的 min_history 一致）
WARMUP_TRADING_DAYS = 251

# 缓存目录下的文件命名
_CACHE_FILES = {
    "calendar": "calendar.csv",
    "index_close": "index_close.csv",
    "close_adj": "close_adj.csv",        # 后复权收盘价（因子用）
    "open_raw": "open_raw.csv",          # 不复权开盘价（T+1 成交用）
    "close_raw": "close_raw.csv",        # 不复权收盘价（市值估值用，口径需 B/C 确认）
    "preclose": "preclose.csv",          # 不复权昨收（涨跌停基准）
    "is_suspended": "is_suspended.csv",  # 停牌布尔矩阵
    "is_st": "is_st.csv",                # ST 布尔矩阵
}
_CACHE_META = "meta.json"


# ======================================================================
# 1. 股票代码规范化
# ======================================================================
def _exchange_of(code: str) -> str:
    """按6位代码推断交易所：6 开头（沪深A股主板/科创板）→ SH，
    0/2/3 开头（深主板/创业板）→ SZ；其余前缀（B股、北交所等）不支持。"""
    first = code[0]
    if first == "6":
        return "SH"
    if first in ("0", "2", "3"):
        return "SZ"
    raise ValueError(
        f"无法识别的股票代码前缀: {code!r}。"
        f"本项目面向沪深A股（沪深300成分股），不支持 {first} 开头的代码。"
    )


def normalize_symbol(raw) -> str:
    """把各种常见写法统一成 `600000.SH` / `000001.SZ` 格式。

    支持：600000 / 600000.SH / sh.600000 / SH600000 / 000001.SZ 等。
    输出格式与 MarketData.close.columns 的契约一致。
    """
    if isinstance(raw, (int, np.integer)):
        raw = str(raw).zfill(6)
    code = str(raw).strip().upper()
    # 形如 sh.600000 / sz.000001
    if "." in code and len(code.split(".")[-1]) == 6:
        prefix, num = code.split(".")
        code = f"{num}.{prefix}"
    # 形如 SH600000
    if len(code) == 8 and code[:2] in ("SH", "SZ"):
        code = f"{code[2:]}.{code[:2]}"
    # 纯6位数字（或数字字符串）
    if code.isdigit() and len(code) == 6:
        code = f"{code}.{_exchange_of(code)}"
    # 最终校验：600000.SH
    parts = code.split(".")
    if len(parts) != 2 or len(parts[0]) != 6 or not parts[0].isdigit() or parts[1] not in ("SH", "SZ"):
        raise ValueError(f"无法解析的股票代码: {raw!r}（示例合法格式：600000.SH）")
    return code


def normalize_symbols(raws: Iterable) -> list[str]:
    """批量规范化代码；重复代码会直接报错（MarketData 契约要求列不可重复）。"""
    out: list[str] = []
    for raw in raws:
        sym = normalize_symbol(raw)
        if sym in out:
            raise ValueError(f"股票代码重复: {sym}")
        out.append(sym)
    return out


def to_baostock_code(symbol: str) -> str:
    """600000.SH → sh.600000（baostock 的代码格式）。"""
    sym = normalize_symbol(symbol)
    num, exch = sym.split(".")
    return f"{exch.lower()}.{num}"


# ======================================================================
# 2. 配置
# ======================================================================
@dataclass
class DataLoaderConfig:
    """数据下载配置。

    start/end 是【回测区间】；本模块会自动把下载起点前移 WARMUP_TRADING_DAYS
    个交易日的缓冲（多下不报错，少下会让 A 的因子算不出来，因此宁多勿少，
    采取"日历前移约 400 个自然日"的保守做法，见 _download_start）。
    """

    start: str                       # 回测起点，如 "2019-01-01"
    end: str                         # 回测终点
    warmup_days: int = WARMUP_TRADING_DAYS   # 预热交易日数，与 A 的 min_history 一致
    index_code: str = "sh.000300"    # 基准指数（沪深300）
    symbols: Optional[Sequence[str]] = None  # None → 用 baostock 当前沪深300快照
    cache_dir: str = "data/cache"    # 本地缓存目录
    use_cache: bool = True           # 缓存命中则不重复下载
    snapshots_path: Optional[str] = None     # 历史成分股快照长表 CSV（date,symbol）

    @property
    def cache_path(self) -> Path:
        return Path(self.cache_dir)


# ======================================================================
# 3. baostock 懒加载客户端（只在本模块处理网络，方便测试时隔离）
# ======================================================================
_BS = None


def _baostock():
    """惰性登录 baostock（login 有全局副作用，测试环境不导入即不触发）。"""
    global _BS
    if _BS is None:
        try:
            import baostock as bs
        except ImportError as exc:  # pragma: no cover
            raise ImportError(
                "未安装 baostock（pip install baostock）。"
                "本模块是唯一依赖 baostock 的数据模块，indicators.py 不依赖它。"
            ) from exc
        lg = bs.login()
        if lg.error_code != "0":
            raise RuntimeError(f"baostock 登录失败: {lg.error_code} {lg.error_msg}")
        _BS = bs
    return _BS


def _query_rows(rs) -> list[list]:
    """把 baostock 的 ResultData 读成行列表。"""
    rows: list[list] = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    if rs.error_code != "0":
        raise RuntimeError(f"baostock 查询失败: {rs.error_code} {rs.error_msg}")
    return rows


def _fetch_calendar(start: str, end: str) -> pd.DatetimeIndex:
    """下载市场交易日历（升序、唯一、无时区 —— 满足 A 的 calendar 契约）。"""
    bs = _baostock()
    rows = _query_rows(bs.query_trade_dates(start_date=start, end_date=end))
    days = [pd.Timestamp(r[0]) for r in rows if r[1] == "1"]
    idx = pd.DatetimeIndex(sorted(set(days)))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    return idx


def _fetch_index_daily(code: str, start: str, end: str) -> pd.Series:
    """下载指数日线收盘价（指数不复权）。"""
    bs = _baostock()
    rows = _query_rows(bs.query_history_k_data_plus(
        code, "date,close", start_date=start, end_date=end,
        frequency="d", adjustflag="3"))
    pairs = [(pd.Timestamp(r[0]), float(r[1])) for r in rows if r[1] != ""]
    s = pd.Series(dict(pairs)).sort_index()
    s.index = pd.DatetimeIndex(s.index)
    return s


def _fetch_stock_daily(symbol: str, start: str, end: str) -> pd.DataFrame:
    """下载单只股票日线，返回不复权字段（open/close/preclose/tradestatus/isST）。"""
    bs = _baostock()
    rows = _query_rows(bs.query_history_k_data_plus(
        to_baostock_code(symbol),
        "date,open,close,preclose,tradestatus,isST",
        start_date=start, end_date=end, frequency="d", adjustflag="3"))
    df = pd.DataFrame(rows, columns=["date", "open", "close", "preclose",
                                     "tradestatus", "isST"])
    df["date"] = pd.to_datetime(df["date"])
    for col in ("open", "close", "preclose"):
        df[col] = pd.to_numeric(df[col].replace("", np.nan), errors="coerce")
    df["is_suspended"] = df["tradestatus"] != "1"   # baostock: 1=正常交易 0=停牌等
    df["is_st"] = df["isST"] == "1"
    return df.set_index("date")


def _fetch_stock_close_adj(symbol: str, start: str, end: str) -> pd.Series:
    """下载单只股票【后复权】收盘价（因子计算专用，契约见 STRATEGY_INTERFACE §2.3）。"""
    bs = _baostock()
    rows = _query_rows(bs.query_history_k_data_plus(
        to_baostock_code(symbol), "date,close",
        start_date=start, end_date=end, frequency="d", adjustflag="1"))
    pairs = [(pd.Timestamp(r[0]), float(r[1])) for r in rows if r[1] != ""]
    s = pd.Series(dict(pairs)).sort_index()
    s.index = pd.DatetimeIndex(s.index)
    return s


def _download_start(config: DataLoaderConfig) -> str:
    """下载起点 = 回测起点前移约 warmup/250*365 个自然日（保守取整）。"""
    start = pd.Timestamp(config.start)
    buffer_days = int(np.ceil(config.warmup_days / 250 * 365)) + 30
    return (start - pd.Timedelta(days=buffer_days)).strftime("%Y-%m-%d")


# ======================================================================
# 4. 价格矩阵校验与对齐（本地纯计算，可离线测试）
# ======================================================================
def validate_price_frame(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """校验一张"行=交易日、列=股票代码"的价格矩阵（NaN 表示无行情，允许）。

    硬性规则（与 A 的契约一致）：
        - 列不可重复、索引须为升序唯一且无时区的 DatetimeIndex；
        - 已填的值必须是正的有限数：0、负数、inf 都视为脏数据直接报错；
        - 停牌/未上市保留 NaN，禁止填 0。
    """
    if df.columns.duplicated().any():
        dup = df.columns[df.columns.duplicated()].tolist()
        raise ValueError(f"{name}: 存在重复的股票代码列 {dup}")
    idx = df.index
    if not isinstance(idx, pd.DatetimeIndex) or idx.tz is not None \
            or not idx.is_monotonic_increasing or idx.has_duplicates:
        raise ValueError(f"{name}: 索引必须是升序、唯一、无时区的 DatetimeIndex")
    vals = df.to_numpy(dtype="float64")
    filled = vals[~np.isnan(vals)]          # NaN=停牌/无行情，允许
    if len(filled) and not np.isfinite(filled).all():
        raise ValueError(f"{name}: 价格不允许为 inf（缺失请用 NaN，不要用 inf 占位）")
    if len(filled) and (filled <= 0).any():
        bad = df.stack()[lambda s: s <= 0]
        raise ValueError(f"{name}: 价格必须为正数，发现 0/负值，例如 {bad.index[0]} = {bad.iloc[0]}")
    return df


def align_frames(frames: Mapping[str, pd.DataFrame],
                 calendar: pd.DatetimeIndex,
                 columns: Sequence) -> dict[str, pd.DataFrame]:
    """把所有矩阵对齐到同一份 (calendar × columns)，缺的补 NaN。

    停牌、未上市不造数：用 NaN 占位，绝不前向填充价格。
    """
    out = {}
    for name, df in frames.items():
        out[name] = df.reindex(index=calendar, columns=list(columns))
    return out


def build_calendar(start: str, end: str, trading_days: Iterable) -> pd.DatetimeIndex:
    """从交易日布尔序列构造目标区间日历（升序、唯一、无时区）。"""
    idx = pd.DatetimeIndex(sorted({pd.Timestamp(d) for d in trading_days}))
    if idx.tz is not None:
        idx = idx.tz_localize(None)
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    return idx[(idx >= lo) & (idx <= hi)]


# ======================================================================
# 5. 成分股快照 → 每日 membership 矩阵
# ======================================================================
def load_snapshots_csv(path) -> pd.DataFrame:
    """读取历史成分股快照长表 CSV（列：date, symbol）。

    symbol 会在读取时统一规范化为 600000.SH 格式；
    date 解析为日期。快照口径（公告日 vs 生效日）由数据提供方保证，
    见 docs/DATA_SOURCE.md §3。
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"找不到历史成分股快照文件: {path}。"
            f"快照 CSV 需包含两列：date（快照生效日期）、symbol（股票代码）。"
            f"获取渠道见 docs/DATA_SOURCE.md。")
    df = pd.read_csv(path, dtype={"symbol": str})
    for col in ("date", "symbol"):
        if col not in df.columns:
            raise ValueError(f"快照文件 {path} 缺少必需列 {col!r}（需 date、symbol 两列）")
    df["date"] = pd.to_datetime(df["date"])
    df["symbol"] = [normalize_symbol(s) for s in df["symbol"]]
    return df.drop_duplicates(subset=["date", "symbol"])


def build_membership(snapshots: pd.DataFrame,
                     calendar: pd.DatetimeIndex,
                     columns: Sequence) -> pd.DataFrame:
    """把快照长表按 as-of 规则展开为每日布尔矩阵（复用 A 的实现，口径唯一）。

    规则：t 日成分股 = 日期 ≤ t 的最近一个快照名单；绝不用未来快照补历史。
    传入 columns 使输出列与 close 完全一致（快照外的股票填 False）。
    """
    return S.build_membership_from_snapshots(snapshots, calendar, columns=list(columns))


# ======================================================================
# 6. 执行行情（C 回测引擎专用）
# ======================================================================
def _limit_pct_matrix(symbols: Sequence[str],
                      calendar: pd.DatetimeIndex,
                      is_st: pd.DataFrame) -> pd.DataFrame:
    """构造每日涨跌停幅度矩阵（小数，如 0.10）。

    规则（2024 年现行制度）：
        - 沪深主板（600/000/001/002/003 开头）：±10%；
        - 创业板（300 开头）：2020-08-24 起 ±20%，此前 ±10%；
        - 科创板（688 开头）：±20%；
        - ST/*ST：±5%（依据 baostock 的 isST 字段逐日判断）。
    涨跌停价 = round(preclose × (1 ± pct), 2)，与交易所规则一致。
    """
    reform_date = pd.Timestamp("2020-08-24")
    pct = pd.DataFrame(0.10, index=calendar, columns=list(symbols))
    for sym in symbols:
        num = sym.split(".")[0]
        if num.startswith("688"):
            pct[sym] = 0.20
        elif num.startswith("300"):
            pct.loc[calendar >= reform_date, sym] = 0.20
    # ST 交易日覆盖为 5%
    st_pct = is_st.reindex(index=calendar, columns=list(symbols)).fillna(False) & True
    pct = pct.mask(st_pct, 0.05)
    return pct


def compute_limit_prices(preclose: pd.DataFrame,
                         is_st: pd.DataFrame,
                         calendar: pd.DatetimeIndex) -> tuple[pd.DataFrame, pd.DataFrame]:
    """由不复权昨收与涨跌幅矩阵计算每日涨停价/跌停价。"""
    pct = _limit_pct_matrix(preclose.columns, calendar, is_st)
    limit_up = (preclose * (1.0 + pct)).round(2)
    limit_down = (preclose * (1.0 - pct)).round(2)
    return limit_up, limit_down


@dataclass
class ExecutionData:
    """C 回测引擎需要的执行行情（与 MarketData 逐日、逐列完全对齐）。

    口径说明（需 B 与 C 最终确认，详见 docs/DATA_SOURCE.md §4）：
        - open/close_raw/preclose 均为【不复权】价格，接近真实可成交价；
        - close_adj（因子口径）与 close_raw（估值口径）并存，禁止混用；
        - limit_up/limit_down 是理论涨跌停价，涨跌停判定规则由 C 实现。
    """

    open: pd.DataFrame          # 不复权开盘价（T+1 开盘模拟成交）
    close_raw: pd.DataFrame     # 不复权收盘价（每日市值/净值更新）
    preclose: pd.DataFrame      # 不复权昨收（涨跌停基准价）
    is_suspended: pd.DataFrame  # 停牌布尔矩阵（True=停牌，不可成交）
    is_st: pd.DataFrame         # ST 布尔矩阵
    limit_up: pd.DataFrame      # 涨停价
    limit_down: pd.DataFrame    # 跌停价


# ======================================================================
# 7. 缓存
# ======================================================================
def save_cache(cache_dir: Path, frames: Mapping[str, pd.DataFrame],
               calendar: pd.DatetimeIndex, meta: Mapping) -> None:
    """把下载结果落到本地 CSV + meta.json（下次运行 use_cache 直接命中）。"""
    cache_dir.mkdir(parents=True, exist_ok=True)
    for key, name in _CACHE_FILES.items():
        if key == "calendar":
            pd.Series(calendar.strftime("%Y-%m-%d")).to_csv(cache_dir / name, index=False, header=False)
        else:
            df = frames.get(key)
            if df is not None:
                df.to_csv(cache_dir / name)
    (cache_dir / _CACHE_META).write_text(
        json.dumps(dict(meta), ensure_ascii=False, indent=2), encoding="utf-8")


def load_cache(cache_dir: Path, symbols: Optional[Sequence[str]] = None):
    """读取缓存；返回 (calendar, frames_dict, meta) 或 None（未命中/已过期）。"""
    meta_file = cache_dir / _CACHE_META
    if not meta_file.exists():
        return None
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    calendar = pd.DatetimeIndex(pd.read_csv(cache_dir / _CACHE_FILES["calendar"],
                                            header=None)[0].map(pd.Timestamp))
    frames: dict[str, pd.DataFrame] = {}
    for key, name in _CACHE_FILES.items():
        if key == "calendar" or not (cache_dir / name).exists():
            continue
        df = pd.read_csv(cache_dir / name, index_col=0)
        df.index = pd.DatetimeIndex(df.index)
        df.columns = [normalize_symbol(c) for c in df.columns]
        if key in ("is_suspended", "is_st"):
            df = df.astype("boolean").fillna(False).astype(bool)
        frames[key] = df
    if symbols is not None and meta.get("symbols") not in (None, list(symbols)):
        # 缓存的股票池与请求不一致 → 视为未命中（宁可重下，不可错配）
        return None
    return calendar, frames, meta


# ======================================================================
# 8. 下载 + 组装 + 校验主流程
# ======================================================================
def fetch_raw_data(config: DataLoaderConfig) -> dict:
    """下载（或读缓存）全部原始数据，返回组装所需的各张矩阵。"""
    cache_dir = config.cache_path
    if config.use_cache:
        cached = load_cache(cache_dir, symbols=list(config.symbols) if config.symbols else None)
        if cached is not None:
            calendar, frames, meta = cached
            if calendar[-1] >= pd.Timestamp(config.end) and calendar[0] <= pd.Timestamp(_download_start(config)):
                print(f"[data_loader] 命中本地缓存 {cache_dir}（下载于 {meta.get('downloaded_at')}）")
                return {"calendar": calendar, **frames, "meta": meta}
            print("[data_loader] 缓存区间不覆盖本次请求，重新下载")

    dl_start = _download_start(config)
    print(f"[data_loader] 从 baostock 下载数据（{dl_start} → {config.end}）…")

    # 1) 交易日历（下载区间，比回测区间更宽，保证预热期完整）
    calendar_full = _fetch_calendar(dl_start, config.end)

    # 2) 基准指数
    index_close = _fetch_index_daily(config.index_code, dl_start, config.end)

    # 3) 股票池：外部指定 or baostock 当前沪深300快照（正式回测必须提供历史快照！）
    if config.symbols:
        symbols = normalize_symbols(config.symbols)
    else:
        bs = _baostock()
        rows = _query_rows(bs.query_hs300_stocks())
        symbols = normalize_symbols(r[1] for r in rows)
        warnings.warn(
            "未提供历史成分股快照，已退回【当前】沪深300名单。"
            "用当前名单回测过去会产生幸存者偏差，正式回测必须提供 "
            "--use-snapshot 历史快照 CSV（见 docs/DATA_SOURCE.md §3）。",
            RuntimeWarning, stacklevel=2)

    # 4) 逐只下载（不复权字段 + 后复权收盘）
    raw_close: dict[str, pd.Series] = {}
    adj_close: dict[str, pd.Series] = {}
    raw_open: dict[str, pd.Series] = {}
    raw_preclose: dict[str, pd.Series] = {}
    suspended: dict[str, pd.Series] = {}
    is_st: dict[str, pd.Series] = {}
    for i, sym in enumerate(symbols, 1):
        daily = _fetch_stock_daily(sym, dl_start, config.end)
        adj = _fetch_stock_close_adj(sym, dl_start, config.end)
        raw_close[sym] = daily["close"]
        raw_open[sym] = daily["open"]
        raw_preclose[sym] = daily["preclose"]
        suspended[sym] = daily["is_suspended"]
        is_st[sym] = daily["is_st"]
        adj_close[sym] = adj
        if i % 50 == 0:
            print(f"[data_loader]   已下载 {i}/{len(symbols)} 只")

    frames = {
        "close_adj":   pd.DataFrame(adj_close),
        "open_raw":    pd.DataFrame(raw_open),
        "close_raw":   pd.DataFrame(raw_close),
        "preclose":    pd.DataFrame(raw_preclose),
        "is_suspended": pd.DataFrame(suspended),
        "is_st":       pd.DataFrame(is_st),
    }
    frames = align_frames(frames, calendar_full, symbols)
    frames["is_suspended"] = frames["is_suspended"].fillna(True)   # 无记录=无法成交，保守处理
    frames["is_st"] = frames["is_st"].fillna(False)

    meta = {
        "source": "baostock",
        "downloaded_at": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "download_range": [dl_start, config.end],
        "backtest_range": [config.start, config.end],
        "adjust_close": "后复权(adjustflag=1)",       # 因子口径
        "adjust_execution": "不复权(adjustflag=3)",   # 执行口径
        "index_code": config.index_code,
        "symbols_source": "explicit" if config.symbols else "baostock query_hs300_stocks(当前快照)",
        "n_symbols": len(symbols),
        "symbols": symbols,
    }
    if config.use_cache:
        save_cache(cache_dir, frames, calendar_full, meta)
        print(f"[data_loader] 已写入缓存 {cache_dir}")
    return {"calendar": calendar_full, **frames, "meta": meta}


def _assemble_frames(config: DataLoaderConfig, data: dict):
    """截取回测区间并做清洗校验，返回 (market, execution, snapshots)。"""
    calendar_full: pd.DatetimeIndex = data["calendar"]
    lo, hi = pd.Timestamp(config.start), pd.Timestamp(config.end)

    # 预热期完整性检查：回测起点之前必须有 ≥251 个交易日
    warmup = calendar_full[calendar_full < lo]
    if len(warmup) < config.warmup_days:
        raise ValueError(
            f"预热期不足：回测起点 {config.start} 之前只有 {len(warmup)} 个交易日，"
            f"因子需要 {config.warmup_days} 根历史K线（含当日共251根）。"
            f"请把下载/缓存起点提前，或推迟回测起点。")

    calendar = calendar_full[(calendar_full >= lo) & (calendar_full <= hi)]

    close_adj = validate_price_frame(data["close_adj"].reindex(calendar), "close_adj")
    open_raw = validate_price_frame(data["open_raw"].reindex(calendar), "open_raw")
    close_raw = validate_price_frame(data["close_raw"].reindex(calendar), "close_raw")
    preclose = validate_price_frame(data["preclose"].reindex(calendar), "preclose")
    columns = list(close_adj.columns)

    index_close = data["index_close"].reindex(calendar)
    if index_close.isna().any():
        missing = index_close[index_close.isna()].index[:3].tolist()
        raise ValueError(f"沪深300指数收盘价在回测区间内缺失（例如 {missing}），契约要求无 NaN")
    if (index_close <= 0).any():
        raise ValueError("沪深300指数收盘价必须为正数")

    # 成分股矩阵：历史快照 as-of 展开（复用 A 的实现）
    if config.snapshots_path:
        snapshots = load_snapshots_csv(config.snapshots_path)
    else:
        snapshots = None
    if snapshots is not None:
        membership = build_membership(snapshots, calendar, columns)
    else:
        # 退路：用 baostock 当前快照构成的"常数矩阵"，仅可用于粗略联调
        bs = _baostock()
        rows = _query_rows(bs.query_hs300_stocks())
        current = set(normalize_symbols(r[1] for r in rows))
        membership = pd.DataFrame([[c in current for c in columns]] * len(calendar),
                                  index=calendar, columns=columns)
        warnings.warn("membership 使用当前沪深300快照回填历史（幸存者偏差！仅限联调）。",
                      RuntimeWarning, stacklevel=2)
    if membership.isna().any().any():
        raise ValueError("membership 不允许 NaN（契约硬约束）")
    membership = membership.astype(bool)

    market = S.MarketData(close=close_adj, index_close=index_close,
                          membership=membership, calendar=calendar)
    # 最终契约校验交给 A 的实现（close 0/负值/inf、日历时区、总行数 ≥251 等）
    S.validate_input_data(market, S.StrategyConfig.official())

    limit_up, limit_down = compute_limit_prices(preclose,
                                                data["is_st"].reindex(calendar), calendar)
    execution = ExecutionData(
        open=open_raw, close_raw=close_raw, preclose=preclose,
        is_suspended=data["is_suspended"].reindex(calendar).astype(bool),
        is_st=data["is_st"].reindex(calendar).astype(bool),
        limit_up=limit_up, limit_down=limit_down)

    # 执行行情与因子行情必须逐日逐列对齐（C 的成交模拟依赖这一点）
    for name, df in (("open", execution.open), ("close_raw", execution.close_raw),
                     ("preclose", execution.preclose)):
        if not df.index.equals(market.calendar) or list(df.columns) != columns:
            raise ValueError(f"执行行情 {name} 与 MarketData 未对齐（索引/列不一致）")

    return market, execution, snapshots


def load_market_data(config: DataLoaderConfig):
    """主入口：返回 (MarketData, ExecutionData, sanity报告字典)。"""
    data = fetch_raw_data(config)
    market, execution, snapshots = _assemble_frames(config, data)
    report = sanity_report(market, execution, config, data.get("meta", {}))
    return market, execution, report


# ======================================================================
# 9. 数据质量自检报告（写进技术报告的数据源说明部分）
# ======================================================================
def sanity_report(market, execution, config: DataLoaderConfig,
                  meta: Mapping = {}) -> dict:
    """输出关键数据质量指标，供技术报告《数据及来源说明》引用。"""
    close = market.close
    n_rows, n_cols = close.shape
    valid = close.notna().to_numpy().sum()
    daily_member = market.membership.sum(axis=1)
    warmup_end = market.calendar[min(config.warmup_days - 1, len(market.calendar) - 1)]
    report = {
        "数据来源": meta.get("source", "baostock"),
        "下载时间": meta.get("downloaded_at", ""),
        "行情区间": f"{market.calendar[0].date()} → {market.calendar[-1].date()}",
        "交易日数": n_rows,
        "股票数": n_cols,
        "有效价格点数": int(valid),
        "收盘价缺失率": round(1 - valid / max(n_rows * n_cols, 1), 4),
        "成分股数量(日均值)": round(float(daily_member.mean()), 1),
        "成分股数量(最少日)": int(daily_member.min()),
        "成分股数量(最多日)": int(daily_member.max()),
        "预热期截止日(首日因子可算)": str(warmup_end.date()),
        "复权口径": "因子=后复权收盘价；执行=不复权开盘/收盘/昨收",
        "契约校验": "strategy.validate_input_data 通过",
    }
    return report


def print_report(report: Mapping) -> None:
    print("\n===== 数据质量自检报告（B 模块）=====")
    for k, v in report.items():
        print(f"  {k}: {v}")


# ======================================================================
# 10. 命令行入口（复现用，见 docs/DATA_SOURCE.md §6）
# ======================================================================
def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="B 数据模块：下载并组装 MarketData/ExecutionData")
    parser.add_argument("--start", required=True, help="回测起点，如 2019-01-01")
    parser.add_argument("--end", required=True, help="回测终点，如 2024-12-31")
    parser.add_argument("--use-snapshot", default=None,
                        help="历史成分股快照长表 CSV（列: date,symbol）路径")
    parser.add_argument("--cache-dir", default="data/cache")
    parser.add_argument("--no-cache", action="store_true", help="忽略已有缓存强制重新下载")
    parser.add_argument("--dump", default="data/output",
                        help="组装结果输出目录（CSV）")
    args = parser.parse_args(argv)

    config = DataLoaderConfig(
        start=args.start, end=args.end,
        cache_dir=args.cache_dir, use_cache=not args.no_cache,
        snapshots_path=args.use_snapshot)
    market, execution, report = load_market_data(config)
    print_report(report)

    out = Path(args.dump)
    out.mkdir(parents=True, exist_ok=True)
    market.close.to_csv(out / "close_adj.csv")
    market.index_close.to_csv(out / "index_close.csv")
    market.membership.astype(int).to_csv(out / "membership.csv")
    execution.open.to_csv(out / "open_raw.csv")
    execution.is_suspended.astype(int).to_csv(out / "is_suspended.csv")
    print(f"[data_loader] 组装结果已输出到 {out}/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
