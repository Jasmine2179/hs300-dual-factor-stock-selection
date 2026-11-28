# 真实数据联调说明（替代 baostock 的完整方案）

> 编写人：D（绩效分析） · 2026-11-27
> 目的：解决"沙箱连不上 baostock、真实数据只能在本机做"的问题

---

## 一、问题根因（为什么之前说连不上）

| 检测项 | 结果 | 说明 |
|---|---|---|
| baostock 库 / DNS / TCP 10030 端口 | ✅ 正常 | 端口能连上 |
| `bs.login()` 私有协议握手 | ❌ 卡死 | **baostock 用私有 TCP 协议**，受限网络的出口代理只放行 HTTP/HTTPS，握手包被拦截 |
| 东方财富 / 新浪 HTTP 行情接口 | ✅ 可用 | 标准 HTTPS，代理放行（偶发 502，加重试即可） |

**一句话结论**：不是"没网"，是 **baostock 的私有协议被网络策略挡了，而 HTTP 行情源是通的**。所以不必依赖本机。

## 二、解决方案：HTTP 数据适配层

新增 `data_source_http.py`，用**东方财富 HTTP 接口**抓真实行情，产出与 B 的 `data_loader.py` **完全一致**的 `MarketData` / `ExecutionData` 结构，A/C/D 代码零改动。

```
原链路：baostock(私有TCP❌) → data_loader → MarketData → A → C → D
新链路：东财HTTP(✅) → data_source_http → MarketData → A → C → D（同样结构）
```

### 数据源与口径

| 数据 | 来源 | 口径 |
|---|---|---|
| 个股后复权收盘价（因子用） | 东财 K线 `fqt=2` | 后复权，避免未来函数 |
| 个股不复权 open/close/preclose（执行用） | 东财 K线 `fqt=0` | 不复权，贴近真实成交价 |
| 沪深300指数（基准） | 东财 `secid=1.000300` | 指数收盘价 |
| 沪深300成分股（股票池） | akshare `index_stock_cons` | 当前 300 只成分股 |
| 涨跌停价 / 停牌 | 复用 B 的 `compute_limit_prices` + 成交量为0判停牌 | 口径与 B/C 一致 |

### 三个工程细节（沙箱代理适配）

1. **curl 子进程 + 重试**：requests 在沙箱有 SSL 证书校验问题，改用 `curl -k` 子进程抓 JSON，代理间歇 502 时自动重试 4 次。
2. **akshare 临时关证书校验**：`index_stock_cons` 走新浪域名，调用时临时 monkeypatch `requests.Session.request` 关闭 verify，用完恢复，避免污染全局。
3. **复权双轨**：严格按 B 的契约，因子=后复权、执行=不复权，两套并存禁止混用。

### 历史成分股快照（v1.1.0 已实现）

`HttpDataConfig` 支持 `snapshots_path` 参数（E 成员审查后对齐文档与代码）：

```python
cfg = HTTP.HttpDataConfig(
    start="2023-01-01", end="2024-12-31",
    snapshots_path="data/snapshots/hs300_history.csv",   # 列: date,symbol
)
market, execution, report = HTTP.build_real_data(cfg)
```

- 传入**符合格式的多时点历史快照**时，membership 用 B 的 `build_membership()`（复用 A 的 as-of 实现）逐日展开，可以消除幸存者偏差。**本次提交并未接入历史快照，正式结果仍为当前池近似，偏差依然存在**；
- 快照需为**多时点历史名单**（如中证官网每半年导出一次），且必须含 `date`、`symbol` 两列。as-of 规则是"t 日成分股 = 日期 ≤ t 的最近一份快照"，因此**只传一份当日快照会导致更早日期全为 False**——单份当前名单不能当历史快照用；
- `data/hs300_symbols_snapshot_20261127.csv` 仅为**本次名单存档参考**（列名为 `symbol,name,include_date`，且含重复代码），**不可直接作为 `snapshots_path` 输入**：列名不匹配，且日期 2026-11-27 晚于回测区间，as-of 展开后历史区间成分股全为 False。
- 不传时退回"当前池近似"，报告字段 `成分股口径` 会如实标注。

## 三、如何复现

```bash
cd quant_system
# 1. 装依赖（比原方案少了 baostock 的依赖困扰）
pip install pandas numpy matplotlib akshare pytest

# 2. 跑真实数据端到端联调
python run_real_pipeline.py

# 3. 全部结果输出到 data/output_real/
```

`run_real_pipeline.py` 与 `run_d_pipeline.py`（合成演示）结构完全一致，唯一差别是把数据源从 `DEMO.make_synthetic_data()` 换成 `HTTP.build_real_data(...)`，A/C/D 代码零改动。

## 四、已知限制（如实声明，答辩要说清）

1. **成分股用"当前快照"**：股票池是下载日的沪深300成分股，回测历史存在**幸存者偏差**（被剔除的个股没纳入）。代码已支持传入多时点历史快照 CSV（`snapshots_path` 参数）彻底消除；受限网络下暂用近似，结论方向可信但幅度偏乐观——答辩须主动说明。
2. **跨日重跑结果会漂移**：每次重跑都实时拉取"当前"成分股名单，名单一旦调整（沪深300 定期/临时调样），同一回测区间的结果会有小幅差异（例：11-27 跑出 +19.63%，E 后续重跑为 +19.32%，差 0.31 个百分点，即名单更新所致）。**复现锚点**：`data/hs300_symbols_snapshot_20261127.csv` 存档了本次名单，用 `HttpDataConfig(symbols=...)` 传入即可精确复现 +19.63% 版本；对外发布以谁跑的版本为准需全组统一（当前约定：以最新重跑为准，报告中注明下载日期）。
3. **停牌判定简化**：用"成交量为0"近似停牌，未接入专门的停牌/ST 标记接口。
4. **预热期空仓**：策略需要 251 个交易日预热（算 250 日动量），预热期内净值为 1.0 水平线不交易，属 A 策略的设计，不是 bug。
5. **网络依赖**：HTTP 接口偶发 502，脚本已加重试；若长时间失败可稍后重跑。

## 五、给 E 整合的对接说明

- 主入口：`data_source_http.build_real_data(HttpDataConfig(start, end, warmup_days=251))` → `(MarketData, ExecutionData, report)`
- 该结构可直接传给 `backtest.run_backtest(market, execution)`，无需任何改动
- 真实数据版指标/图表已产出在 `data/output_real/`，可直接用于技术报告和答辩 PPT
