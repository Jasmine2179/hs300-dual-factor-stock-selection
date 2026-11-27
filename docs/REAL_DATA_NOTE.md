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

1. **成分股用"当前快照"**：股票池是今天的沪深300成分股，用它回测历史存在**幸存者偏差**（被剔除的股票没纳入）。正式做法应从中证官网导出历史成分股快照 CSV，传给 `snapshots_path`。本次为受限网络下的可行近似，结论方向可信但幅度偏乐观。
2. **停牌判定简化**：用"成交量为0"近似停牌，未接入专门的停牌/ST 标记接口。
3. **预热期空仓**：策略需要 251 个交易日预热（算 250 日动量），预热期内净值为 1.0 水平线不交易，属 A 策略的设计，不是 bug。
4. **网络依赖**：HTTP 接口偶发 502，脚本已加重试；若长时间失败可稍后重跑。

## 五、给 E 整合的对接说明

- 主入口：`data_source_http.build_real_data(HttpDataConfig(start, end, warmup_days=251))` → `(MarketData, ExecutionData, report)`
- 该结构可直接传给 `backtest.run_backtest(market, execution)`，无需任何改动
- 真实数据版指标/图表已产出在 `data/output_real/`，可直接用于技术报告和答辩 PPT
