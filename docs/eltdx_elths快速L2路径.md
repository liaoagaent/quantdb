# eltdx / elths 快速 L2 路径优化（2026-12-22）

> 目标：不依赖 Wind 网盘下载，用本地 Rust `eltdx` `.tck/.img` + `elths.history_depth10` 补齐 L2 快照精度。
> 结论：**共享适配层修正后，`.img` 快速路径已大幅接近官方；elths 覆盖可继续小幅提升快照精度，并保持网络请求可并行。**

## 1. 已落地优化

### 1.1 公式/适配层（对 `.img`、elths、Wind 全部生效）

1. **官方快照行集重建** `l2.prepare_snapshot_frame`
   - 快照截断到 `15:01:30`（保留 15:00 收盘竞价 print 及前几笔盘后行）；
   - 删除原始午休行，按官方规则补齐：SH 11:30:00–12:59:30 每 30 秒 180 行；SZ 11:31:00–12:59:00 每 60 秒 89 行；复制上午最后一条原始快照（`volume=0`）；
   - 过滤仅保留 `bid_price1 > 0`（`ask=0` 的停牌行保留给成交量分段因子，价差/深度模块自身过滤）。
2. **SZ 逐笔委托 `U` 类型保留**（`l2.py` `.tck` 适配）
   - `.tck` 中 SZ 委托类型编码：`50('2')→A`、`49('1')→D`、`85('U')→U`；`U` 不再并入 A，但计入总事件与多样性熵；
   - 修复 `flow_order_type_diversity`、`flow_cancel_rate`、`flow_order_quality` 等对官方逐值一致。
3. **新增 `build_l2_elths.py` 混合路径**
   - 以 `.img` 的行集合（时间戳覆盖通常优于 elths）为底，按时间戳覆盖 elths `history_depth10` 的精确股数十档报价；
   - 保留 `.img` 在收盘集合竞价阶段更完整的十档深度，避免 elths 收盘竞价只返回 1 档导致的深度因子偏差；
   - 无 `.img` 时自动退回纯 elths；无 elths 数据时退回 `.img`；无需 TDX 桌面客户端。
4. **Wind 路径口径已同步固化**（见 `docs/L2_Wind数据试验_20261218.md`）。

## 2. 2026-12-18 5 股影子对比（同一批 600519/000001/300750/000002/688981）

| 路径 | 单元 ≤1e-4 占比 | 中位相对误差 | P90 | P99 | 单次耗时 |
|---|---:|---:|---:|---:|---:|
| 旧 `.img` v3（未修正行集/U 类型） | 79.3% | 0 | 1.41% | 31.1% | — |
| 新 `.img` 快速路径（`build_l2_daily.py`） | **84.1%** | 0 | **0.119%** | **7.2%** | 5 股 5.1s（1 并发） |
| 新 elths+`.img` 混合路径（`build_l2_elths.py`） | **84.8%** | 0 | **0.101%** | 7.4% | 5 股 14.1s（含登录/网络 1 并发） |
| Wind v5（高精度对照） | 95.5% | 0 | 0.0002% | 0.124% | 全市场 12 并发 1211s（需网盘） |

- elths 网络基准：40 只 / 4 进程 / 5.7s（约 0.57s/股/worker，登录无冲突）；单股 L2 12 模块计算约 0.26s；全市场 12 并发下网络耗时可与计算重叠，预计约 12–15 分钟（`.img` 全市场构建约 9.5 分钟）。
- 相比旧 `.img`：单元逐值率 +4.8pp，P99 误差 31.1%→7.2%，且不依赖 Wind 大盘下载；Wind 仍作为周更/关键日校准的最高精度对照源。

## 3. 使用方式

```bash
# 快速主路径：Rust 采集 .tck/.img 后生成
python tools/ashare_daily/collect_l2.py --date 20261218 --workers 12
python tools/ashare_daily/build_l2_daily.py --date 20261218 --workers 12

# 可选增强：叠加 elths 精确股数十档
python tools/ashare_daily/build_l2_elths.py --date 20261218 --workers 12 \
  --output-dir temp/shadow_elths_20261218

# 高精度对照（有 Wind 原始数据时）
python tools/ashare_daily/build_l2_wind.py --date 20261218 \
  --wind-root <Wind CSV 目录> --workers 12
```

## 4. 仍需注意

- `.img`/elths 相对官方仍有约 15% 单元误差（主要来自 TDX 极少快照缺失/挂单量取整、elths 与 Wind 在集合竞价/收盘竞价的采样差异）；若用于最终替换官方，建议继续按周做影子对比。
- 20261221 正式分区尚未用新 `l2.py` 重建；重建后可去掉旧口径误差，但仍受 `.img` 源精度限制。
