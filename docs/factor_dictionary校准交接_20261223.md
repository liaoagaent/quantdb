# factor_dictionary 校准交接记录（2026-12-23）

> 用途：新会话继续 `factor_dictionary` 公式/数值校准时的完整上下文。
> 当前分支：`my-dev`，最新提交：`c16e9bed6 fix(factor-dictionary): 对齐非l2标的累计复权因子水平，单日exact达0.9774`（后续第九轮已更新至 round17，见文末第 10 节）。
> 当前工作区：代码无未提交改动；默认参考快照已更新为 `round15` 结果。

## 1. 目标与约束

- 只做 A 股；官方 QuantDB 历史只读保留，不覆盖/重算历史；每日增量按 key 合并保留官方历史。
- 默认只用本地缓存/TDX/Tushare；需要联网时显式 `--online`；不得泄露 `.env` / `KEENABLE_API_KEY` / `TUSHARE_TOKEN`。
- 571 列、L1、L2 继续完善；公式覆盖必须在 20261215~18 多日逐日均优于原 V5 文档公式后，才写入 `COLUMN_FORMULA_OVERRIDES`。
- 临时产物放 `temp/`，文档放 `docs/`；后端/L1 改动保持现有 schema。
- 用户要求考虑内存和性能（Polars 未安装，DuckDB 已用于面板 ETL）；不要为了去 pandas 引入正确性回归，也不要按单日过拟合。

## 2. 当前核对指标

官方基准：`data/quantdb/6_ml_datasets/factor_dictionary/dt=20261218/data.parquet`。

### 20261218 单日（round15 最终快照）

| 指标 | 第六轮(`7471d164e`) | 第七轮(`6af2e83b9`) |
|---|---:|---:|
| 340 公式列平均 exact | 0.9630 | **0.9658** |
| 340 公式列平均 `abs<0.005` | 0.9969 | **0.9969** |
| exact≥99% 列数 | 317 | **318** |
| `abs<0.005`≥99% 列数 | 337 | **337** |
| 230 基础列 | 全对齐 | **全对齐** |

- 扩展列架构与官方完全一致：`FLOAT` 340 / `DOUBLE` 227 / `BIGINT` 3 / `VARCHAR` 1 / `TIMESTAMP` 1。
- 非完全匹配（`exact<0.999` 或 `abs<0.005<0.999`）列从 40 列降至 **36 列**。
- `abs<0.005<0.99` 严重列仍为 3 列：`feat_wq_a045`、`feat_vol_ac1_b3`、`feat_wq_a015`。
- 20261218 单日核对报告：`temp/fd_report_round15.md`、`temp/factor_dictionary_validate_round15.json`。

### 四日合并（20261215~18，`validate_factor_dictionary_multiday.py`）

- 340 列平均 exact **0.9459**，平均 `abs<0.005` **0.9845**，exact≥99% 列 **305**，`abs<0.005`≥99% 列 **331**。
- `f13_0221` 四日平均 close 0.9937 → **0.9976**（各日 0.9939/0.9941/0.9933/0.9935 → 0.9983/0.9985/0.9969/0.9967）。
- `feat_chip_prt` 四日平均 close 0.9987 → **0.9996**（20261216 达 1.0）。
- 其余列无实质回归（`feat_vol_ac1_b3` 仅在数值路径切换时有约 0.003 的 close 波动，最终保留 pandas Cython 滚动核）。
- 多日结果文件：`temp/factor_dictionary_validate_round14_multiday.json`、`temp/fd_multiday_validate_round14.md`（round15 仅把输出写成 FLOAT32，多日脚本是表达式直算 float64，故合并指标与 round14 相同）。

## 3. 已完成代码改动（当前 HEAD）

文件：`tools/ashare_daily/ashare_daily/factor_expr_np.py`

- `_obs_ewm`：纯 NumPy 实现 pandas `ewm(alpha, adjust=False, ignore_na=False)` 语义；对实际列数据与 pandas 逐值一致（maxdiff 0~3.6e-12）。注意：alpha 恰好 0.5 时 pandas 3.0.6 的原生 Cython 行为与通用公式不同，但当前公式未使用 span=3/alpha=0.5。
- `MASS`：改用 `_obs_ewm` 两次，先填充 EWM 再按原始 high/low 缺失屏蔽。
- `MEAN`：改用 `_kahan_rolling_sum(mean=True)`；滚动 add/remove + Kahan 补偿，解决 `c > MEAN(c, w)` 在 `c` 与均线差 1 ULP 时的 tie 判定。例：601999 在 20260929 的均值与当前 close 差约 4.6e-14。
- `SUM`：保留分块 prefix-sum `_prefix_rolling_sum`（速度优先，避免 SUM 数值路径影响 MASS 等已对齐列）。
- `_stable_pair_rolling`（CORR/COV）与 `_rolling_std`：保留 pandas Cython rolling 核，并按列分块（限制单次临时矩阵内存）；单日全量重建约 140~152 秒。
- 保留前几轮修复：`DECAY` 有效权重归一化、`CORR/COV/STD` 稳定中心化路径、`Z/WINSOR_Z` 排除 `ret` 全 NaN 列、`PSY/PSYMA` NaN 比较按 0、`QTL` min_periods=`floor(w/2)+1`、`vwap` 零成交量 NaN、`A` 原始成交额（万元）、`log_vol=LOG(volume)` 零成交量 NaN、隐藏 `+1` 常数恢复（共 121 条 `COLUMN_FORMULA_OVERRIDES`）。

文件：`tools/ashare_daily/ashare_daily/factor_dictionary.py`

- 扩展 340 公式列写出时转为 `FLOAT32`，与官方 storage schema 一致；修复 `Alpha191_159`（exact .0552→1.0）、`JQ110_EMA5`（.9943→1.0）、`JQ110_AR`（.9990→1.0）、`JQ110_CCI_010`、`gtja_040` 等 float32 舍入列。

默认参考快照：

- `data/ashare_build/reference/6_ml_datasets/factor_dictionary/dt=20261218/data.parquet` 已替换为 `temp/fd_test_round15/.../data.parquet`。

## 4. 剩余低因子清单（20261218，单日）

### A. `abs<0.005 < 0.99`（3 列，严重）

| 因子 | exact | abs<0.005 | maxdiff | 公式/根因 |
|---|---:|---:|---:|---|
| `feat_wq_a045` | 0.0447 | 0.1812 | 0.4755 | `-1.0*R(MEAN(REF(c,5),20))*CORR(c,v,2)*R(CORR(SUM(c,5),SUM(c,20),2))`；短窗 CORR 近 tie/浮点路径敏感 |
| `feat_vol_ac1_b3` | 0.0685 | 0.8320 | 0.0225 | `R(CORR(SIGN(DELTA(v,1)), REF(SIGN(DELTA(v,1)),1),60))`；±1 序列 CORR 数学并列/数值路径敏感 |
| `feat_wq_a015` | 0.2392 | 0.9812 | 0.0976 | `-1.0*SUM(R(CORR(R(h),R(v),3)),3)`；短窗 R(CORR) 排名 tie 敏感 |

### B. `0.99 ≤ abs<0.005 < 0.999`（9 列）

| 因子 | exact | abs<0.005 | maxdiff |
|---|---:|---:|---:|
| `Alpha191_064` | 0.4605 | 0.9908 | 0.0678 |
| `Alpha191_090` | 0.5493 | 0.9923 | 0.0316 |
| `feat_wq_a003` | 0.9575 | 0.9927 | 0.0208 |
| `Alpha191_036` | 0.5381 | 0.9929 | 0.0221 |
| `Alpha191_074` | 0.5583 | 0.9935 | 0.0194 |
| `feat_wq_a050` | 0.5606 | 0.9935 | 0.0337 |
| `feat_wq_a016` | 0.6418 | 0.9950 | 0.0376 |
| `feat_wq_a013` | 0.6317 | 0.9954 | 0.0487 |
| `f13_0221` | 0.9956 | 0.9967 | 0.0774 |

### C. 其余非完全匹配列（`close≥0.999`，但 exact 或 close 未到 0.999）

`Alpha191_179`(ex=.1135, close=.9998)、`Alpha101_039`(.9047/.9998)、`feat_jltp_tp`(.9907/.9998)、`feat_esg_ddrec`(.9925/.9998)、`feat_snr_l3`(0/1)、`feat_sfag_sf`(0/1)、`feat_yyc_step_ma21`(0/1)、`feat_vol_ridge_cnt`(.0263/1)、`feat_nac_diff_ma21`(.2870/1)、`feat_wq_a029`(.9310/1)、`feat_yunyue_cai_ma21`(.9430/1)、`feat_rvsb_rv`(.9868/1)、`feat_gbsk_sk`(.9871/1)、`Alpha191_157`(.9964/1)、`feat_wq_a040`(.9954/1)、`Alpha101_020`(.9918/1)、`Alpha191_012`(.9937/1)、`feat_wq_a066`(.9971/1)、`Alpha101_073`(.9981/1)、`Alpha191_156`(.9981/1)、`a101_018`(.9989/1)、`feat_eifa_01`(.9981/1)、`feat_lg_mix`(.9981/1)、`gtja_008`(.9987/1) 等（共 36 列非完全匹配，见 `temp/fd_report_round15.md`）。

> 其中很多 maxdiff≈`1.79e-4`（=1/5583）或更小，属于单档排名漂移/float32 尾数/截面统计 1e-4 级偏移，`abs<0.005` 均为 1.0。

## 5. 关键根因调查结论（新会话可直接复用）

### 5.1 `f13_0221` / `feat_chip_prt`（已通过 Kahan 均值改善）

- 残差来自 `IF(c > MEAN(c,w), ...)` 在 `c` 与窗口均值几乎相等时的浮点并列判定（例如 601999 在 20260929、002496 在 20261013、603183 在 20261112）。
- 原 prefix-cumsum 均值误差约 1e-13~1e-14 会翻转 `>`；Kahan 滚动均值后四日逐日均改善，且无其他列回归。
- 剩余少量误差（f13 close 0.9967、chip close 0.9994）仍是极少数 tie/floating 判定差异，可继续用更精确的窗口均值（如 exact fsum/更高精度）验证，但注意性能。

### 5.2 低价量 R(CORR/COV) 类（约 10 列）根因收窄

- `feat_wq_a003 = -CORR(R(o),R(v),10)`：
  - 5218 只官方标的中 4995 只与基准完全一致；
  - 147 只可由**某一天 R(o) 恰好少 1 个 rank 单位（1/5583）**精确解释（大多方向为 -1，少数其他日/方向）；
  - 失败集中于 rank 约 2300~2950（价格约 15~21 元）区间；
  - 测试过：全局 R 宇宙 mask、剔除 920097/301639、extra symbols 用 unadjusted/forward/最新复权重算、价格 round 2~8 位、float32 价格、l2/bw 混合历史，均未改善或显著变差；官方 5218 行的 base open/close/volume 与面板在各日期均 0 误差。
  - 仍需查明：官方公式引擎内部的 `o/c/...` 与额外 365 个非输出标的（360 BJ + 5 非 BJ）的历史价格/复权口径是否存在细微差别；或官方 rank 的实际输入宇宙有差异。
- `feat_wq_a013/a016`（`R(COV(R(c/h),R(v),5))`）与 `feat_wq_a003` 同源：COV 数值算法（pandas/中心化/prefix/Welford）给出的 rank 完全一致，说明差异来自输入 rank 或排名宇宙而非 COV 公式。
- `Alpha191_064/090/036/074`、`feat_wq_a050` 同样依赖 `R(CORR(..., R(price), R(v), 短窗))`，官方 `R(RANK)` 近 tie 排序路径未知。
- `feat_wq_a045`：`CORR(c,v,2)` 数学上 ±1，官方排名结果对窗口2 的浮点尾数/并列分组极敏感；已测试 prefix/pandas/direct/ideal-sign 等路径，当前 pandas 路径相对最好但 close 仅 0.18（预测 `corr` 与官方仍约 0.95）。
- `feat_vol_ac1_b3`：±1 序列 60 日自相关；pandas rolling 路径 close≈0.832，prefix≈0.829，pure Welford≈0.719，direct two-pass≈0.733；保留 pandas Cython 滚动核。
- 20261218 上对 12 个低列比较 CORR 实现：pandas Cython 总体最优；prefix/Welford 在 `feat_wq_a015`、`Alpha191_064/090/074`、`feat_wq_a050` 等均更差或有 maxdiff 爆点（例如 prefix 让 Alpha191_064 maxdiff 0.27），不要切回旧 prefix。

### 5.3 Z 标准化 +1 个 0 的怪现象（未解决，需避免过拟合）

- `feat_snr_l3 = Z(CORR(c, log_vol, 60))` 与 `feat_sfag_sf = Z(-1 * CORR(ret, log_vol, 10))`：
  - 官方输出对官方 5218 行的线性回归残差仅 2.5e-8（即官方值是官方 raw CORR 的精确 Z 变换），但官方 Z 使用的 mean/std 与我们的差距恰好等于“在我们有效 raw 值集合中再加一个 0 样本”的统计量：
    - 20261218 `feat_snr_l3`: n=5575，no-zero dm=+4.9e-5/ds=+1.18e-5，+zero dm=2.2e-11/ds=-1.2e-10；`feat_sfag_sf`: n=5579，+zero dm=-1.4e-10/ds=2.9e-10。
  - 但该现象**并非所有日期都有**：snr 在 20261215 无需加 0，16~18 需加 0；sfag 15~17 单加 0 也对不齐（要求的额外值约 0.067/0.043/0.016，18 日才约 0）。
  - 直接给所有 Z 列统一补 0 会破坏 `feat_astk_tk`、`feat_auto_ap`、`feat_mk_amt_ac`、`feat_ieph_ie`、`feat_d3_combo_cs_z` 等大量原本完全匹配的列，**禁止全局补零**。
  - 20261215~18 各日缺失有效 CORR 的 c-finite 标的中，920097.BJ/920113.BJ/603213.SH/920085.BJ 等随上市/历史增长；官方额外样本来源仍待定位（可能是某 extra 标的/内部面板边界）。
- `feat_yyc_step_ma21 = MEAN(Z(CORR(ret, log_vol, 20)), 21)` 同样受该 Z 统计偏移影响，current close≈0.9992、exact=0；零补丁能降 maxdiff 但未完全解决。

### 5.4 开源公式核对记录

参考库位于 `temp/ref_repos/`：`jqdatasdk`、`daic_alpha191.py`、`daic_factor_ops.py`、`qlib`、`temp/ref_repos/daic_alpha191.py` 等。

- `Alpha191_036`: JQ 文档公式 `RANK(SUM(CORR(RANK(VOLUME), RANK(VWAP)), 6), 2)` 与 V5 一致，确认。
- `Alpha191_090`: `RANK(CORR(RANK(VWAP), RANK(VOLUME), 5)) * -1` 与 V5 一致，确认。
- `Alpha191_074`:
  - JQ 文档为 `RANK(CORR(SUM((LOW*0.35)+(VWAP*0.65),20), SUM(MEAN(VOLUME,40),20), 7)) + RANK(CORR(RANK(VWAP),RANK(VOLUME),6))`（第二个输入是 `SUM(MEAN(v,40),20)`）；
  - 实测该变体在 20261218 close 仅 **0.0194**，而 V5 `MEAN(v,40)` 变体 close **0.9931** → 官方 QuantDB 确实使用 V5 形式，不要改。
- `Alpha191_064`:
  - JQ 文档含 `RANK(MEAN(VOLUME,60))` 且整体取负，实测与官方 close 0 / maxdiff 2，远差于 V5（close≈0.99）；
  - V5 公式 `MAX2(R(DECAY(CORR(R(vwap),R(v),4),4)), -R(DECAY(MAX2(CORR(R(c),MEAN(v,60),4),13),14)))` 与官方高度一致，不要照搬 JQ。
- 结论：剩余低列基本不是公式文本错，而是 `R/CORR` 短窗数值/并列排名与官方引擎浮点路径差异；继续改公式文本风险大，需以多日证据验证。

## 6. 常用复现命令

```powershell
# 单日构建（约 140~152s）
$env:PYTHONPATH="tools\ashare_daily;."
.venv\Scripts\python.exe -m ashare_daily.factor_dictionary --date 20261218 --workers 8 --cache-size 16 --out-root temp\fd_test_round16

# 单日验证
.venv\Scripts\python.exe tools\ashare_daily\validate_factor_dictionary.py `
  --src temp\fd_test_round16\factor_dictionary\dt=20261218\data.parquet `
  --out-json temp\factor_dictionary_validate_round16.json `
  --out-md temp\fd_report_round16.md

# 四日验证
.venv\Scripts\python.exe tools\ashare_daily\validate_factor_dictionary_multiday.py `
  --dates 20261215,20261216,20261217,20261218 `
  --out-json temp\factor_dictionary_validate_round16_multiday.json `
  --out-md temp\fd_multiday_validate_round16.md
```

环境：`.venv` 有 numpy 1.26.4、pandas 3.0.6、duckdb 2.0.0、pyarrow 17.0.0；**没有 polars**（新增需 rebuild 镜像），没有 pytest/ruff，提交前用 `python -m py_compile`。

## 7. 关键文件/产物

- `tools/ashare_daily/ashare_daily/factor_expr_np.py`：公式引擎（Kahan mean、EWM/MASS、CORR/COV/STD、Z/R、DECAY 等）。
- `tools/ashare_daily/ashare_daily/factor_dictionary.py`：面板构建、公式执行、输出 FLOAT32。
- `temp/ref_repos/`：开源公式/算子参考。
- `temp/fd_test_round15/factor_dictionary/dt=20261218/data.parquet`：最新最终快照（已复制到默认 reference 路径）。
- `temp/factor_dictionary_validate_round15.json` / `temp/fd_report_round15.md`：单日验证。
- `temp/factor_dictionary_validate_round14_multiday.json` / `temp/fd_multiday_validate_round14.md`：四日验证。
- `temp/fd_probe.py`、`temp/fd_test_a045.py`、`temp/fd_grid_corr_impl.py`：前期 a045/CORR 探测脚本。
- `temp/aligned_bw_recent.parquet`、`temp/unaligned_unadj_recent.parquet`、`temp/unaligned_fwd_recent.parquet`：近 15 日复权/不复权/前复权对照数据（临时）。
- `docs/factor_dictionary多日核对_20261215_18.md`、`docs/factor_dictionary自建核对报告_20261222.md`、`docs/因子公式联网核对与优化记录_20261222.md`、`docs/26数据集自建覆盖矩阵.md`、`docs/26数据集更新方式与时间清单.md`：已更新的正式文档。

## 8. 建议下一步

1. 只做**多日可复现**的改动：任何公式覆盖先跑 20261215~18 逐日对比，避免单日过拟合。
2. 优先查 `feat_snr_l3` / `feat_sfag_sf` 的 Z 统计额外样本来源：逐日列出 missing c-finite 标的、raw CORR 值、官方隐含 Z 均值/方差，重点对比 20261215~18 新上市/停牌 extra 标的（920085/920097/920113/603213/301661 等）以及官方 `CORR` 对极短有效样本（count=0/1）的行为；不要全局 Z 补零。
3. 继续定位 R(o)/R(c)/R(l)/R(h)/R(vwap) 的 `1/5583` 排名漂移：验证官方额外 365 个非输出标的（360 BJ + 5 非 BJ）在官方公式面板中的实际数值/复权来源；核对 `daily_backward` vs `l2` 历史 19/day 差异与官方内部面板是否一致；可用多列 `R(o/c/h/l/vwap)` 联合反推官方 rank 值，但仍要防止单日过拟合。
4. 不要切回 prefix CORR 或 pure Welford CORR（多列回归更差）；如需性能优化，优先保持 pandas Cython rolling 核的分块内存方案，或先确认 Polars/DuckDB 不改变数值语义再考虑。
5. 当前 36 列非完全匹配中，大量是 `exact` 严格阈值/float32 尾数/单档 rank 漂移；短期可优先做不影响 `abs<0.005` 的文档记录与多日验证，不要为了 exact 引入新 hack。

## 9. 2026-12-24 第八轮（数据源对齐）

- **不改公式文本**：`factor_dictionary.load_panel` 对无 `l1_l2_factors` 覆盖的标的修复 `daily_backward/unadjusted` 累计复权因子非单调回落（当前仅 `920978.BJ`，峰值因子 `1.08278366` 被 `1.05984745` 回落；按 `峰值/最新值` 对全历史常数缩放，收益序列不变）。
- 四日合并：平均 exact **0.9459 → 0.9567**，abs<0.005 **0.9845 → 0.9847**，exact≥99% 列 **305 → 316**，abs<0.005≥99% 列 **331 → 332**。
- 20261218 单日：平均 exact **0.9658 → 0.9774**，abs<0.005 **0.9969 → 0.9971**，exact≥99% 列 **318 → 328**，abs<0.005≥99% 列 **337 → 338**；非完全匹配列 **36 → 20**；`feat_wq_a003/a013/a016/Alpha191_064/090/036/074/feat_wq_a050/Alpha101_020/feat_yunyue_cai_ma21` 等四日均值达到/接近 exact 1.0。
- 最新产物：`temp/fd_test_round16/`（已复制到默认 reference）、`temp/factor_dictionary_validate_round16.json`、`temp/fd_report_round16.md`、`temp/factor_dictionary_validate_round16_multiday.json`、`temp/fd_multiday_validate_round16.md`；正式文档已更新第 13 节。


## 10. 2026-12-24 第九轮：l2 单日复权因子异常修复

- `load_panel` 新增 l2 覆盖标的的单日复权因子凹/尖修复：对复权因子相对前后最近有效交易日越界的单元钳制回邻域区间（本轮 5 个单元：`000615.SZ 20251229`、`000525.SZ 20250618`、`600360.SH 20250626/20250819`、`600603.SH 20251029`）。
- 单日 20261218：平均 exact **0.9774 → 0.9777**，abs<0.005 **0.9971**，exact≥99% 列 **328 → 329**，abs<0.005≥99% 列 **338**；非完全匹配列 **20 → 18**。
- 四日合并：平均 exact **0.9567 → 0.9570**，abs<0.005 **0.9847**，exact≥99% 列 **316 → 317**，abs<0.005≥99% 列 **332**。
- 本轮显著提升：`feat_esg_ddrec`、`feat_jltp_tp` 单日 exact 达 **1.0000**，`Alpha101_039` 0.9062→0.9986（close 1.0）；另修复 `feat_vol_valley_ma21`、`JQ110_EMAC_120`、`f13_0654`、`f13_0670`、`feat_albk_al`、`gtja_023` 等尾数。
- 剩余 18 列非完全匹配中，仅 `feat_wq_a045`、`feat_vol_ac1_b3` 两列 `abs<0.005<0.99`；公式文本已对照 QuantDB/公开 Alpha101/191 核对一致，属窗口 2/±1 序列 CORR 的浮点并列排名噪声，勿按单日过拟合。


## 11. 2026-12-24 第十轮：全市场单日复权因子尖峰修复

- `load_panel` 单日相邻有效因子区间钳制扩展到全部标的，共修复 23 个单日因子单元（新增 `920978.BJ 20260710` 伪尖峰钳制回 `1.082784` 等）。
- 20261218 单日：`feat_gbsk_sk` exact **0.9871→1.0000**（maxdiff 1.29e-5→1e-6），`Alpha101_039` exact **0.9986→1.0000**；exact≥99% 列 **329→330**，非完全匹配列 18，abs<0.005≥99% 列 338。
- 四日合并：平均 exact **0.9570→0.9589**，abs<0.005 0.9847，exact≥99% 列 317，abs<0.005≥99% 列 332；无列回归。
- 最新产物：`temp/fd_test_round18/`（已复制到默认 reference）、`temp/factor_dictionary_validate_round18.json`、`temp/fd_report_round18.md`、`temp/factor_dictionary_validate_round18_multiday.json`、`temp/fd_multiday_validate_round18.md`。


## 12. 2026-12-24 第十一轮：短窗 CORR 平移原点核 + pandas SUM

- Keenable 联网确认残差列公式文本一致；通过公开 `quantzone.daily_factor_engine.kernels` 行为推导：窗口 4~10 的官方 `CORR` 等价于“首个有效观测作原点 + 平移二阶矩 + 分开 sqrt”，`SUM` 等价于 pandas Kahan 滚动 sum。
- `factor_expr_np.py`：新增 `_shifted_pair_corr_rolling`（`mode=corr and 4<=w<=10`）；`SUM` 改用分块 `_pandas_rolling_sum`；`MEAN` 保留 `_kahan_rolling_sum`；移除 `_prefix_rolling_sum`。
- 20261218 单日：平均 exact **0.9777→0.9778**，abs<0.005 **0.9971→0.9979**；exact≥99% 列保持 **330**，abs<0.005≥99% 列 **338**，非完全匹配列 **21→17**。`feat_wq_a045` close **0.1810→0.4450**、`feat_wq_a029` exact **0.9402→0.9580**、`Alpha191_064/090`、`feat_wq_a050`、`feat_wq_a003` exact→**1.0000**。
- 四日合并：平均 exact **0.9589→0.9590**，abs<0.005 **0.9847→0.9854**，exact≥99% 列 317，abs<0.005≥99% 列 332，无列/日期回退。
- 最新产物：`temp/fd_test_round21/`（已复制到默认 reference）、`temp/factor_dictionary_validate_round21.json`、`temp/fd_report_round21.md`、`temp/factor_dictionary_validate_round21_multiday.json`、`temp/fd_multiday_validate_round21.md`。


## 13. 2026-12-24 计算效率优化（按公式回看窗口裁剪面板）

- `factor_dictionary.py`：新增 `_formula_lookback`（解析公式 AST 的平移/滚动/递归算子回看长度；EMA/SMA/MASS/PSYMA 或未知算子按全历史处理），`_worker_eval` 只保留 `lookback + 2` 行加目标行参与求值，替代每个公式都对 `900 × 5735` 全历史求值。
- 对依赖有状态滚动核（pandas sum/corr、Kahan mean）浮点历史、会引发近 tie 排名翻转的 19 列保留全历史求值（`_FULL_PANEL_COLUMNS`），并在切片求值时继承全市场的 `_z_valid_cols` 掩码。
- 20261218 全量快照构建：**145s 量级 → 45.3s**（8 workers，含面板加载与写盘）；产物 `temp/fd_test_round22/.../data.parquet` 与 round21 快照 **571 列逐位完全一致**（含全部 340 公式列），单日校验指标不变（exact 0.9778 / abs<0.005 0.9979，330/338 列）。


## 14. 2026-12-24 官方字段全量核对 + AR/BR/BOLL_DN 半窗样本数修复（round24）

- 完整官方字段详情页 `factors-fields.html` 571/571 列逐列核对：`V5_FIELDS` 基准公式与文档完全一致；121 处生效差异均在 `COLUMN_FORMULA_OVERRIDES`（115 纯 `+1e-12→+1`、5 语法/别名/局部平滑、1 语义覆盖 `f13_0534` 且官方快照验证 exact=1.0）。明细见 `docs/factor_dictionary官方字段对照表_20261224.md` / `.csv`。
- 修复 `AR` / `BR` / `BOLL_DN` 的 `min_periods` 从满窗 `n` 改为 `_mp(n)=floor(n/2)+1`：`JQ110_AR/ARBR/BR/boll_down` 4 列（688845.SH 边界）由 `nan_mismatch=1` 变为 **exact=1.0 / close=1.0 / maxdiff=0 / nan_mismatch=0**（四日均一致），`TDXGS_AR_26/BR_26` 无回归。
- 20261218 round24：340 公式列完全匹配 **323 列**，剩余 exact<1.0 **17 列**（close<0.99 2 列），`nan_mismatch>0` **0 列**；默认 reference 已更新为 `temp/fd_test_round24`。


## 15. 2026-12-24 CCI 去人工 epsilon（round25）

- 按官方 CCI 公式 `(TYP-MA)/(0.015*AVEDEV)` 去掉 `factor_expr_np.py` 中 CCI 分母的人工 `+1e-12`。
- `JQ110_CCI_010` 四日全部达到 `exact=1.0 / close=1.0 / maxdiff=0 / nan_mismatch=0`。
- 20261218 round25：完全匹配 **324 列**，剩余 exact<1.0 **16 列**（close<0.99 仅 `feat_wq_a045`、`feat_vol_ac1_b3` 2 列）；ref 更新为 `temp/fd_test_round25`。


## 16. 2026-12-24 DECAY 整数权重顺序修复（round26）

- `DECAY`/`DECAYLINEAR` 改为未预归一化的整数权重 `1..w` 点积后除有效权重和，匹配官方浮点舍入。
- `Alpha191_035` 四日全部达到 **exact=1.0 / maxdiff=0**，其他列无回归。
- 20261218 round26：完全匹配 **325 列**，剩余 exact<1.0 **15 列**（`nan_mismatch>0` 0 列，close<0.99 2 列）；ref 更新为 `temp/fd_test_round26`。
