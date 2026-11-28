# -*- coding: utf-8 -*-
"""
data_source_http.py —— 真实行情适配层（HTTP 数据源，替代 baostock）

=====================================================================
为什么需要这个模块？
=====================================================================
B 成员的 data_loader.py 硬性依赖 baostock 的私有 TCP 协议（端口 10030）。
在部分受限网络（如本项目的开发沙箱）里，TCP 能连但协议握手会被代理拦截，
导致 bs.login() 永久卡死。而标准 HTTP/HTTPS 行情接口（东方财富）可用。

本模块用【东方财富 HTTP 行情接口】抓取真实数据，产出与 B 完全一致的
MarketData / ExecutionData 结构，从而让 A 的策略、C 的回测、D 的绩效分析
全都可以在真实数据上端到端跑通——无需改动任何 A/B/C/D 的既有代码。

复权口径严格对齐 B 的契约（见 STRATEGY_INTERFACE.md §2.3）：
    - 因子用【后复权】收盘价（东财 fqt=2）
    - 执行用【不复权】open/close/preclose（东财 fqt=0）
    - 两套价格并存，禁止混用

=====================================================================
公开函数（每个都附 函数名 / 输入 / 输出，供 E 整合调用）
=====================================================================
    fetch_kline_em   : 抓单只标的历史 K 线（带重试）
    fetch_index_em    : 抓沪深300指数日线
    fetch_hs300_cons  : 抓沪深300当前成分股 + 纳入日期
    build_real_data   : 主入口，返回 (MarketData, ExecutionData, report)

Author: D 成员（绩效分析）
Version: 1.0.0
"""
from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

# 复用 B 的规范化/组装函数与 A 的 MarketData 契约，保证口径唯一
import data_loader as DL
import strategy as S

__all__ = [
    "fetch_kline_em", "fetch_index_em", "fetch_hs300_cons",
    "build_real_data", "HttpDataConfig",
]

_EASTMONEY_KLINE = (
    "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    "?fields1=f1,f2,f3,f4,f5,f6"
    "&fields2=f51,f52,f53,f54,f55,f56,f57,f58,f59,f60,f61"
    "&ut=7eea3edcaed734bea9cbfc24409ed989&klt=101&secid={secid}"
    "&beg={beg}&end={end}&lmt=100000&fqt={fqt}"
)
# fields2: 日期,开盘,收盘,最高,最低,成交量,成交额,振幅,涨跌幅,涨跌额,换手率
_KLINE_COLS = ["date", "open", "close", "high", "low", "volume", "amount",
               "amplitude", "pct_chg", "chg", "turnover"]

_REFERER = "https://quote.eastmoney.com/"


# ======================================================================
# 1. 底层 HTTP 抓取（curl 子进程 + 重试，绕开 requests 证书/代理问题）
# ======================================================================
def _curl_json(url: str, retries: int = 4, timeout: int = 25) -> Optional[dict]:
    """用 curl 抓 URL 并解析 JSON；代理间歇 502 时自动重试。

    函数名: _curl_json
    输入: url(str) 目标URL; retries(int) 重试次数; timeout(int) 单次超时秒
    输出: dict|None —— 解析成功的 JSON；全部失败返回 None
    """
    for attempt in range(retries):
        try:
            r = subprocess.run(
                ["curl", "-ksS", "-m", str(timeout),
                 "-H", f"Referer: {_REFERER}",
                 "-H", "User-Agent: Mozilla/5.0", url],
                capture_output=True, text=True)
            if r.returncode == 0 and r.stdout.strip():
                return json.loads(r.stdout)
        except Exception:
            pass
        time.sleep(1.2 * (attempt + 1))
    return None


def _em_secid(symbol: str) -> str:
    """把 '600000.SH' 转成东财 secid（1.沪 / 0.深）。

    函数名: _em_secid
    输入: symbol(str) B规范代码，如 '600000.SH'
    输出: str —— 东财 secid，如 '1.600000'
    """
    num, ex = symbol.split(".")
    return ("1." if ex.upper() == "SH" else "0.") + num


# ======================================================================
# 2. 公开抓取函数
# ======================================================================
def fetch_kline_em(symbol: str, start: str, end: str, fqt: int = 0) -> pd.DataFrame:
    """抓单只标的的历史日线（东方财富）。

    函数名: fetch_kline_em
    输入:
        symbol(str)  B规范代码，如 '600000.SH'
        start(str)   起始日 'YYYY-MM-DD'
        end(str)     结束日 'YYYY-MM-DD'
        fqt(int)     复权类型：0=不复权, 1=前复权, 2=后复权
    输出:
        DataFrame, index=DatetimeIndex(date), columns=[open,close,high,low,volume,amount]
        —— 全部为 float；无数据返回空 DataFrame（带列）
    """
    secid = _em_secid(symbol)
    url = _EASTMONEY_KLINE.format(secid=secid, beg=start.replace("-", ""),
                                   end=end.replace("-", ""), fqt=fqt)
    data = _curl_json(url)
    if not data or not data.get("data") or not data["data"].get("klines"):
        return pd.DataFrame(columns=_KLINE_COLS[1:7])

    rows = []
    for line in data["data"]["klines"]:
        parts = line.split(",")
        if len(parts) < 6:
            continue
        rows.append(parts[:7] if len(parts) >= 7 else parts[:6] + ["0"])
    df = pd.DataFrame(rows, columns=_KLINE_COLS[:len(rows[0])] if rows else _KLINE_COLS)
    df["date"] = pd.to_datetime(df["date"])
    for col in ("open", "close", "high", "low", "volume", "amount"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.set_index("date").sort_index()
    keep = [c for c in ("open", "close", "high", "low", "volume", "amount") if c in df.columns]
    return df[keep]


def fetch_index_em(start: str, end: str) -> pd.Series:
    """抓沪深300指数（000300）日线收盘价（东方财富，secid=1.000300）。

    函数名: fetch_index_em
    输入: start(str) 起始日; end(str) 结束日
    输出: Series, index=DatetimeIndex(交易日), value=指数收盘价(float)
    """
    url = _EASTMONEY_KLINE.format(secid="1.000300", beg=start.replace("-", ""),
                                   end=end.replace("-", ""), fqt=0)
    data = _curl_json(url)
    if not data or not data.get("data") or not data["data"].get("klines"):
        return pd.Series(dtype=float)
    pairs = []
    for line in data["data"]["klines"]:
        parts = line.split(",")
        if len(parts) >= 3 and parts[2]:
            pairs.append((pd.Timestamp(parts[0]), float(parts[2])))
    s = pd.Series(dict(pairs)).sort_index()
    s.index = pd.DatetimeIndex(s.index)
    s.name = "index_close"
    return s


def fetch_hs300_cons() -> pd.DataFrame:
    """抓沪深300当前成分股（优先 akshare 全量 300 只，失败回退东财）。

    函数名: fetch_hs300_cons
    输入: 无
    输出: DataFrame, columns=[symbol, name, include_date]
          —— symbol 为 B 规范代码（600000.SH），include_date 为纳入日期
    说明: akshare 的 index_stock_cons 走独立域名，返回完整 300 只，
          比东财 clist（分页只给 100 只且常被代理挡）更可靠。
    """
    symbols = []
    # 通道一：akshare（全量 300 只）
    # 沙箱代理会做 TLS 中间人，需临时关闭 requests 证书校验才能走通新浪域名
    try:
        import urllib3
        import requests as _rq
        urllib3.disable_warnings()
        _orig = _rq.Session.request
        def _noverify(self, *a, **kw):
            kw["verify"] = False
            return _orig(self, *a, **kw)
        _rq.Session.request = _noverify
        try:
            import akshare as ak
            df = ak.index_stock_cons(symbol="000300")
            for code in df["品种代码"].astype(str):
                if code.isdigit() and len(code) == 6:
                    symbols.append(DL.normalize_symbol(code))
        finally:
            _rq.Session.request = _orig   # 恢复，避免污染全局
    except Exception:
        pass
    # 通道二：东财 clist 回退（补全）
    if len(symbols) < 300:
        url = ("https://push2.eastmoney.com/api/qt/clist/get"
               "?pn=1&pz=600&po=1&np=1&fltt=2&invt=2"
               "&fid=f3&fs=b:BK0500&fields=f12,f14")
        data = _curl_json(url)
        if data and data.get("data") and data["data"].get("diff"):
            for item in data["data"]["diff"]:
                code = str(item.get("f12", ""))
                if code.isdigit() and len(code) == 6:
                    sym = DL.normalize_symbol(code)
                    if sym not in symbols:
                        symbols.append(sym)
    if not symbols:
        raise RuntimeError("成分股接口全部失败，无法构造股票池")
    # 纳入日期接口暂不可靠，用当前日期作为统一起点，报告声明局限
    today = pd.Timestamp.today().strftime("%Y-%m-%d")
    return pd.DataFrame({"symbol": symbols, "name": "", "include_date": today})


# ======================================================================
# 3. 主入口
# ======================================================================
@dataclass
class HttpDataConfig:
    """真实数据下载配置（对齐 DataLoaderConfig 的核心字段）。

    字段名: start/end 回测区间; warmup_days 预热交易日; symbols 股票池;
           index_code 基准; snapshots_path 历史成分股快照CSV; snapshot_mode 成分股模式
    """
    start: str
    end: str
    warmup_days: int = 251
    index_code: str = "000300"
    symbols: Optional[list] = None
    snapshots_path: Optional[str] = None   # 历史成分股快照长表CSV（列: date,symbol）；None→当前池近似
    snapshot_mode: str = "current"   # current=当前成分股固定池（报告须声明幸存者偏差）


def _download_start(start: str, warmup_days: int) -> str:
    """把下载起点前移 warmup_days 个交易日（按 1.45 倍自然日估算）。"""
    d = pd.Timestamp(start) - pd.Timedelta(days=int(warmup_days * 1.45) + 30)
    return d.strftime("%Y-%m-%d")


def _resolve_membership(close_adj_df: pd.DataFrame,
                        susp_df: pd.DataFrame,
                        calendar: pd.DatetimeIndex,
                        snapshots_path: Optional[str]):
    """构造每日成分股矩阵（消除幸存者偏差的正规入口）。

    函数名: _resolve_membership
    输入:
        close_adj_df(DataFrame) 后复权收盘价矩阵（决定输出列）
        susp_df(DataFrame)      停牌布尔矩阵
        calendar(DatetimeIndex) 交易日历
        snapshots_path(str|None) 历史成分股快照长表CSV路径（列: date,symbol）
    输出:
        (DataFrame membership, str 口径说明)
        —— 有快照时用 B 的 as-of 展开复用 A 的实现（消除幸存者偏差）；
           无快照时退回"当前池近似"（notna & 非停牌），报告须声明偏差。
    """
    if snapshots_path:
        snapshots = DL.load_snapshots_csv(snapshots_path)
        membership = DL.build_membership(snapshots, calendar,
                                         columns=list(close_adj_df.columns))
        note = "历史成分股快照 as-of 展开（消除幸存者偏差）"
        return membership, note
    membership = close_adj_df.notna() & ~susp_df
    note = "当前沪深300成分股固定池（存量偏差，报告须声明）"
    return membership, note


def build_real_data(config: HttpDataConfig):
    """主入口：用 HTTP 真实数据构造 MarketData + ExecutionData + 质量报告。

    函数名: build_real_data
    输入: config(HttpDataConfig) 下载配置
    输出: (MarketData, ExecutionData, dict)
          —— 与 B 的 load_market_data() 返回结构完全一致，可直接喂给 A/C/D
    """
    dl_start = _download_start(config.start, config.warmup_days)
    print(f"[http] 下载区间 {dl_start} → {config.end}（含预热 {config.warmup_days} 交易日）")

    # 1) 股票池
    if config.symbols:
        symbols = [DL.normalize_symbol(s) for s in config.symbols]
    else:
        cons = fetch_hs300_cons()
        symbols = list(cons["symbol"])
    print(f"[http] 股票池 {len(symbols)} 只（{config.snapshot_mode} 快照）")

    # 2) 指数日线（交易日历以指数为准）
    index_close = fetch_index_em(dl_start, config.end)
    if index_close.empty:
        raise RuntimeError("沪深300指数下载失败")
    calendar = pd.DatetimeIndex(index_close.index)
    print(f"[http] 指数 {len(index_close)} 交易日")

    # 3) 逐只下载：后复权收盘价 + 不复权开收昨收
    close_adj, open_raw, close_raw, preclose = {}, {}, {}, {}
    is_suspended, is_st = {}, {}
    for i, sym in enumerate(symbols, 1):
        adj = fetch_kline_em(sym, dl_start, config.end, fqt=2)["close"]
        raw = fetch_kline_em(sym, dl_start, config.end, fqt=0)
        if adj.empty or raw.empty:
            continue
        close_adj[sym] = adj.reindex(calendar)
        open_raw[sym] = raw["open"].reindex(calendar)
        close_raw[sym] = raw["close"].reindex(calendar)
        preclose[sym] = raw["close"].shift(1).reindex(calendar)
        is_suspended[sym] = raw["volume"].reindex(calendar).fillna(0).eq(0)
        is_st[sym] = pd.Series(False, index=calendar)
        if i % 25 == 0 or i == len(symbols):
            print(f"[http]   已下载 {i}/{len(symbols)} 只")

    close_adj_df = pd.DataFrame(close_adj).reindex(calendar)
    open_raw_df = pd.DataFrame(open_raw).reindex(calendar)
    close_raw_df = pd.DataFrame(close_raw).reindex(calendar)
    preclose_df = pd.DataFrame(preclose).reindex(calendar)
    susp_df = pd.DataFrame(is_suspended).reindex(calendar).fillna(True).astype(bool)
    st_df = pd.DataFrame(is_st).reindex(calendar).fillna(False).astype(bool)

    # 4) membership：有历史快照则 as-of 展开（消除幸存者偏差），否则当前池近似
    membership, membership_note = _resolve_membership(
        close_adj_df, susp_df, calendar, config.snapshots_path)

    # 5) 涨跌停价（复用 B 的实现，口径唯一）
    limit_up, limit_down = DL.compute_limit_prices(preclose_df, st_df, calendar)

    # 6) 组装 MarketData / ExecutionData
    market = S.MarketData(
        close=close_adj_df,
        index_close=index_close.reindex(calendar),
        membership=membership,
        calendar=calendar,
    )
    execution = DL.ExecutionData(
        open=open_raw_df,
        close_raw=close_raw_df,
        preclose=preclose_df,
        is_suspended=susp_df,
        is_st=st_df,
        limit_up=limit_up,
        limit_down=limit_down,
    )

    # 7) 契约校验（复用 A 的校验函数，确保喂给策略的数据合法）
    S.validate_input_data(market)

    warmup_end = calendar[min(config.warmup_days - 1, len(calendar) - 1)]
    report = {
        "数据来源": "东方财富 HTTP 行情接口（真实数据，替代 baostock）",
        "下载时间": pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S"),
        "行情区间": f"{calendar[0].date()} → {calendar[-1].date()}",
        "交易日数": len(calendar),
        "股票数": close_adj_df.shape[1],
        "收盘价缺失率": round(1 - close_adj_df.notna().to_numpy().sum()
                        / max(close_adj_df.size, 1), 4),
        "预热期截止日(首日因子可算)": str(warmup_end.date()),
        "复权口径": "因子=后复权收盘价(fqt=2)；执行=不复权开/收/昨收(fqt=0)",
        "成分股口径": membership_note,
        "契约校验": "strategy.validate_input_data 通过",
    }
    print("[http] 数据组装完成，契约校验通过")
    return market, execution, report


if __name__ == "__main__":
    cfg = HttpDataConfig(start="2023-01-01", end="2024-12-31")
    m, e, r = build_real_data(cfg)
    DL.print_report(r)
