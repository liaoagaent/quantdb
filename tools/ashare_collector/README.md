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

## 快照 v2 和离线重放

更新本地 eltdx 后重编采集器。建议另选新目录，保留旧文件用于逐列回归。
`img` v2 继续输出整手 `bid_vol`、`ask_vol`，追加以下定长数组。

| 字段 | 类型 | 用法 |
|---|---|---|
| `bid_shares[10]`、`ask_shares[10]` | u8 | 按原档号排列的整数股数 |
| `bid_shares_valid[10]`、`ask_shares_valid[10]` | u1 | 1 表示该档有可用股数，含有效零股 |
| `totals_valid[4]` | u1 | 累计笔数、成交股数、委买总股数、委卖总股数的有效标记 |

文件头记录版本、单位、记录数和来源。在线采集保留源大小及服务端声明的 MD5。
`source.issues` 记录异常行号和原始字段。遇到无效时间、非连续重复或非法数字时，
构建因子输入会报错。唯一时刻的时间回退单独记录，仍按源顺序使用。
`tck` 保持 v1，新增来源信息与成交笔数。旧 `img` v1 仍可读取，无法从整手列找回余股。

如已保留原始容器，可在仓库根目录离线重放。日期和后缀代码须与源文件对应。
命令按单文件执行，目标已存在时拒绝覆盖。

```powershell
$collector = 'tools/ashare_collector/target/release/ashare-collector.exe'
& $collector replay 20261221 000001.SZ ./input/000001.img temp/l2_v2
& $collector replay 20261221 000001.SZ ./input/000001.tck temp/l2_v2
```

### 只读复核

回放保留同一时刻的中间状态，再按时间保留最后状态。有效源股数受保护。
THS 只在代码、上海交易日、时间、侧别、档号和正价格一致且单位为股时覆盖缺少源股数的档位。
无匹配时沿用经过校验的逐笔恢复值或整手换算值。THS 不增加行，也不覆盖成交价。

```powershell
$env:PYTHONPATH = 'tools/ashare_daily;.;D:/gitProject/elths/src'
$env:PYTHONUTF8 = '1'
& .venv/Scripts/python.exe tools/ashare_daily/audit_l2_alignment.py --date 20261221 `
    --raw-root temp/l2_v2 --wind-root D:/BaiduNetdiskDownload/20261221/20261221 `
    --symbols-file docs/l1_l2_factors跨日样本_20261228.txt --workers 2 `
    --report-dir temp/l2_review_v2
```

样本复核需预先准备列表内全部股票。去掉 `--symbols-file` 会核对全量候选。
加 `--ths-dir <目录>` 可同时复核混合路径，目录按交易日分开，文件命名如
`000001.SZ.hd1`，内容为 elths 的 `history_depth10_audit(...).response`。
请保留原请求参数以供核对，尤其当响应中没有证券代码时。
审计脚本不联网，只写报告。请为每次复核选择独立的报告目录。

- `alignment_YYYYMMDD.jsonl` 按股列出输入摘要、分时段行数、双向缺失时间、重复次数、
  共同时间戳的字段差异、推算行来源及混合覆盖统计。时间使用上海日内毫秒。
- `summary_YYYYMMDD.json` 汇总库存和验收范围，`tdx_*.tsv`、`hybrid_*.tsv`
  分列统计 211 个因子的精确差异。完整 Wind 因子基线另用 `audit_l1_l2.py --wind-root` 复核。
- 存在错误、缺少候选、混合整股回退、因子值或类型差异时返回非零。
  返回零只表示所选范围内的因子检查通过。原始行集、字段完整性及数据来源须单独复核。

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
