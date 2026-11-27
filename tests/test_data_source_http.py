# -*- coding: utf-8 -*-
"""data_source_http.py 单元测试（纯逻辑，不依赖网络）。

测试对象的期望值均可纸笔验算：
    - _em_secid: 沪市=1.前缀，深市=0.前缀
    - _download_start: 起点前移 warmup*1.45+30 自然日
Author: D 成员
"""
import sys, os
from pathlib import Path

import pytest
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import data_source_http as H


def test_secid_shanghai():
    """沪市代码 → 东财 secid 前缀 1.。"""
    assert H._em_secid("600000.SH") == "1.600000"
    assert H._em_secid("601318.SH") == "1.601318"
    assert H._em_secid("688001.SH") == "1.688001"


def test_secid_shenzhen():
    """深市代码 → 东财 secid 前缀 0.。"""
    assert H._em_secid("000001.SZ") == "0.000001"
    assert H._em_secid("000858.SZ") == "0.000858"
    assert H._em_secid("300750.SZ") == "0.300750"


def test_download_start_moves_back():
    """下载起点必须早于回测起点（含预热缓冲）。"""
    start = "2023-01-01"
    dl = H._download_start(start, warmup_days=251)
    assert pd.Timestamp(dl) < pd.Timestamp(start)
    # 251*1.45+30 ≈ 394 天缓冲
    delta = (pd.Timestamp(start) - pd.Timestamp(dl)).days
    assert 390 <= delta <= 400


def test_download_start_smaller_warmup():
    """预热越短，缓冲越小。"""
    big = H._download_start("2023-01-01", 251)
    small = H._download_start("2023-01-01", 60)
    assert pd.Timestamp(small) > pd.Timestamp(big)


def test_kline_cols_defined():
    """K线列定义含必需的 OHLCV 字段。"""
    for col in ("open", "close", "high", "low", "volume"):
        assert col in H._KLINE_COLS


def test_http_config_defaults():
    """HttpDataConfig 默认值合理。"""
    cfg = H.HttpDataConfig(start="2023-01-01", end="2024-12-31")
    assert cfg.warmup_days == 251
    assert cfg.snapshot_mode == "current"
    assert cfg.index_code == "000300"
