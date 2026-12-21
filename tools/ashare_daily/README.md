# tools/ashare_daily

A 股数据自建日更的独立代码包（放在项目内，独立于官方 QuantDB 同步链路）。

## 目录

```
tools/ashare_daily/
  README.md
  collect_l2.py                 # 封装 Rust 采集器：构造股票池 + 调用 ashare-collector
  ashare_daily/
    __init__.py
    l2_io.py                    # Rust 列式二进制 .bin.gz 的读取/校验/summary
  tests/
    test_l2_io.py
```

Rust 采集器源码在 `tools/ashare_collector/`（构建产物不入库）。

## 当前已实现（阶段 P2 起步）

1. **Rust L2 原始采集器**（`tools/ashare_collector`）：
   - 数据源：eltdx hishf 历史高频通道（`2020-12` 起；盘后当前交易日亦可取）
   - 产物：`tck`（逐笔委托/成交/撤单，毫秒时间戳）与 `img`（3 秒十档快照），gzip 压缩列式二进制
   - 并发、重试、断线重连、断点续跑（跳过已有文件）、manifest/summary 合并
2. **Python 封装/读取器**（本目录）：
   - `collect_l2.py`：传入 `--date`，会自动从 `data/quantdb/1_kline_data/daily_forward`
     取最新 `≤ date` 的分区作为股票池（也可 `--codes` / `--codes-file` 指定），调用 Rust 采集器
   - `ashare_daily/l2_io.py`：无 eltdx 依赖，直接读 `.bin.gz` 为 numpy/pandas，便于后续因子引擎使用

## 使用

```bash
# 1) 构建 Rust 采集器（首次）
cd tools/ashare_collector && cargo build --release

# 2) 小样本 smoke
python tools/ashare_daily/collect_l2.py --date 20261221 \
  --codes 600519.SH,000001.SZ --workers 2 --out-root data/ashare_l2_raw

# 3) 全市场（股票池来自官方 daily_forward 最新分区）
python tools/ashare_daily/collect_l2.py --date 20261221 --workers 8

# 4) 读取校验
python -m tools.ashare_daily.ashare_daily.l2_io data/ashare_l2_raw/dt=20261221/tck/600519.SH.bin.gz
# 或在仓库根目录:
python tools/ashare_daily/ashare_daily/l2_io.py data/ashare_l2_raw/dt=20261221/img/600519.SH.bin.gz
```

环境要求：
- `eltdx` 源码仓库位于相邻目录 `../eltdx`（`tools/ashare_collector` 的 Cargo path 依赖，与现有
  `tools/tdx_auto_download_and_sync.py` 一致）；
- L2 凭证目录默认 `D:\l2capture`，可用 `--credentials` 或 `ELTDX_L2_CREDENTIALS` 覆盖；
- 不需要通达信桌面客户端运行。

## 数据目录约定

- 原始 L2 staging：`data/ashare_l2_raw/dt=YYYYMMDD/{tck,img}/`（本地临时/短期保留，不进 26 个官方
  数据集清单，不写入 `data/quantdb`）
- 官方/自建最终数据集仍写入 `data/quantdb/...`（P3 因子引擎产出 `l1_factors` / `l1_l2_factors`）
- 参考：`docs/A股数据自建日更方案.md`、`docs/P0_数据源探测结果.md`、`docs/A股因子口径清单.md`

## 后续阶段

- P1：L1 日更工厂（复权/估值/技术指标/features_daily/l1_factors）
- P2 剩余：elths 第二源/校验、全市场采集验证、staging 清理策略、每日调度脚本
- P3：L2 因子引擎（211 列，按模块实现并与官方周更影子对比）
- P4：影子运行、切换、监控
