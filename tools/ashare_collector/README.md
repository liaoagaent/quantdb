# ashare-collector（Rust）

A 股日更数据的独立 Rust 采集器（**阶段 P2**）。当前实现 `l2` 子命令：通过 `eltdx-l2` 的
`hisf` 历史高频通道（2020-12 起，盘后当日也可取），并发下载/解码：

- `.tck`：逐笔委托 / 逐笔成交 / 撤单事件（保留毫秒时间戳 `HHMMSSmmm`、channel、seq、order ids）
- `.img`：3 秒十档快照（十档价量、委买/委卖均价与总量、成交统计等）

不依赖通达信桌面客户端运行，不需要 7719/7709 ACL 登录，只需要 eltdx L2 凭证目录
（默认 `D:\l2capture`，或 `--credentials` / 环境变量 `ELTDX_L2_CREDENTIALS`；5 个 bin 文件齐全）。

> 依赖本地相邻仓库 `../eltdx`（`eltdx-l2` crate，path 依赖），与项目现有 Python 工具
> `tools/tdx_auto_download_and_sync.py` 依赖 `D:\gitProject\eltdx\src` 的做法一致。

## 构建

```bash
cd tools/ashare_collector
cargo build --release
# 产物: target/release/ashare-collector.exe
```

## 使用

```bash
# 直接调用（示例：2 只股票）
tools/ashare_collector/target/release/ashare-collector.exe l2 \
  --date 20261221 \
  --codes "600519.SH,000001.SZ" \
  --kinds tck,img \
  --workers 4 \
  --out-root data/ashare_l2_raw

# 通过项目 Python 封装（推荐；自动从官方数据湖构造全市场股票池）
python tools/ashare_daily/collect_l2.py --date 20261221 --workers 8
```

常用参数：

| 参数 | 默认 | 说明 |
|---|---|---|
| `--date YYYYMMDD` | 必填 | 交易日（也接受 `YYYY-MM-DD`） |
| `--codes-file PATH` / `--codes CSV` | — | 股票代码列表；支持 `600519.SH` / `sh600519` / `600519` |
| `--out-root PATH` | `data/ashare_l2_raw` | 输出根目录 |
| `--kinds tck,img` | `tck,img` | 采集类型 |
| `--workers N` | `8` | 并发 hishf 连接数 |
| `--credentials PATH` | env 或 `D:\l2capture` | L2 凭证目录 |
| `--timeout-ms N` | `15000` | 连接/IO 超时 |
| `--delay-ms N` | `0` | 每只股票完成后的休眠（限速用） |
| `--retries N` | `2` | 单只失败重试次数（断线会自动重连） |
| `--limit N` | `0` | 只处理前 N 只（调试） |
| `--progress-every N` | `100` | 进度日志间隔 |
| `--force` | 关 | 覆盖已存在输出；默认跳过已存在文件（断点续跑） |

## 输出

```
<out-root>/dt=YYYYMMDD/
  tck/<symbol>.bin.gz      # 逐笔/委托/撤单列式二进制
  img/<symbol>.bin.gz      # 3 秒十档快照列式二进制
  manifest.jsonl           # 每只股票每条链路的 status/records/bytes/elapsed_ms/error（多次运行会合并）
  summary.json             # 本次运行统计 + manifest 聚合状态
```

`<symbol>` 为后缀式（如 `600519.SH`、`000001.SZ`、`920001.BJ`）。二进制格式见
`src/main.rs` 文件头注释与 Python 读取器 `tools/ashare_daily/ashare_daily/l2_io.py`：

- gzip 流内：magic `AQCOL001` + header_len(u32 LE) + header JSON + 列块（little-endian）
- `tck` 列：`rec_type(u2), time_ms(u4), price(f8), volume_shares(u4), channel(u4), seq(u4), order_type_or_side(u1), exec_type_or_side(u1), buy_order_id(u4), sell_order_id(u4)`
  - `rec_type=0` 委托事件；`rec_type=1` 成交/撤单事件（`exec_type_or_side == b'C'` 为撤单）
  - 价格单位元；`volume_shares` 单位股（原始 `.tck` 已经是股，已含零股）
  - `time_ms` 为 `HHMMSSmmm`（如 `91500060` = 09:15:00.060）
- `img` 列：`time_ms(u4)`、`pre_close/open/high/low/last/limit_up/limit_down/weighted_bid_price/weighted_ask_price/total_amount(f8)`、`total_trades/total_volume_shares/total_bid_volume_shares/total_ask_volume_shares(u8)`、`bid_px[10]/ask_px[10](f8)`、`bid_vol[10]/ask_vol[10](u8)`；档位不足 10 档补 0。

## 冒烟验证（2026-12-21）

- 5 只股票（600519.SH、000001.SZ、300750.SZ、688981.SH、601398.SH），4 并发，14.4s 完成；
  生成 5 组 tck+img。
- 600519.SH 20261221：tck 81,452 事件 = 委托 39,790 + 成交 23,827 + 撤单 17,835；
  与 elths `history_orders/history_cancels/history_ticks`、eltdx `L2Session.day()` 对账一致
  （elths ticks 少 4 条，已知口径差异）。
- 000001.SZ 20261221：成交 93,993 笔、成交量 107,766,812 股、成交额 1,270,585,914.85 元，
  与 eltdx 日线（volume 107,766,816 股 / amount 1,270,585,856 元）基本一致（零股/尾差）。

## 后续（阶段 P2/P3）

- P2：补全市场股票池脚本（`collect_l2.py` 已支持从官方 `daily_forward` 取最新≤目标日的股票池）、
  增加 elths 作为第二源/校验、原始数据短期保留与清理策略、每日调度入口。
- P2/P3：`img` 时间戳对齐检查（`.img` 含开盘前/收盘后快照与个别时间跳变，因子计算需按
  交易时段过滤并统一到 3 秒网格）；逐笔方向/撤单口径与官方因子对齐。
