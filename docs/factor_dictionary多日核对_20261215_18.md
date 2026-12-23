# factor_dictionary 多日核对与公式校准（2026-12-15 ~ 2026-12-18）

> 目标：用连续 4 个交易日官方 `factor_dictionary` 快照交叉验证 V5 公式口径，避免只对 20261218 单日过拟合。
> 工具：`tools/ashare_daily/validate_factor_dictionary_multiday.py`
> 面板：`data/ashare_fin_cache/factor_panel/panel_20261218_900.npz`（同一 900 日面板取 4 行）
> 官方基准：`data/quantdb/6_ml_datasets/factor_dictionary/dt={20261215,20261216,20261217,20261218}/data.parquet`

## 1. 多日核对口径

- 340 个 V5 扩展列（基础 230 列保持对齐）逐日逐 symbol 比较：
  - `exact = |src-ref| < 1e-5`
  - `close5e3 = |src-ref| < 5e-3`
- 官方 snapshots 每交易日约 5,217~5,219 行；多日平均指标比单日更能识别公式结构错误。

## 2. 校准前基线（4 日均值）

| 指标 | 20261218 单日（旧） | 20261215~18 多日均值（校准前） |
|---|---:|---:|
| 340 列平均 exact | 0.7168 | 0.7134 |
| 340 列平均 abs<0.005 | 0.8903 | 0.8825 |
| 平均 exact≥99% 列 | 223 | 219 |
| 平均 abs<0.005≥99% 列 | 278 | 272 |

## 3. 本轮按多日证据新增的官方口径覆盖（`COLUMN_FORMULA_OVERRIDES`）

| 列 | 原 V5 文档公式（差异项） | 多日校准后公式 | 多日均 abs<0.005（前→后） | 最差日 abs<0.005（后） | 多日均 exact（前→后） |
|---|---|---|---:|---:|---:|
| `feat_hivol_ret_std21` | `MEAN(IF(...),21) / (STD(ret,21)+1e-12)` | `MEAN(IF(STD(ret,5)>MEAN(STD(ret,5),21),ret,0),21)`（去掉末尾 `/STD(ret,21)`） | 0.0257 → **0.9999** | 0.9998 | 0.0033 → **0.0798** |
| `feat_ratf_rf` | `R(-MEAN(turn,20) / (STD(ret,20)+1e-12))` | `R(-MEAN(turn,20))`（去掉 `/STD(ret,20)`） | 0.0526 → **0.8519** | 0.8436 | 0.0010 → **0.0415** |
| `feat_gbsk_sk` | `Z(STD(ret,120)) + Z(turn/(MEAN(turn,120)+1e-12))` | `Z(STD(ret,120)) + Z(turn)` | 0.0101 → **0.2728** | 0.2488 | 0.0000 → 0.0004 |
| `feat_diff_beta3` | `CORR(DELTA(log_vol,1),ret,60) * (STD(ret,60)/(STD(DELTA(log_vol,1),60)+1e-12))` | `CORR(DELTA(log_vol,1),ret,60) * STD(ret,60)` | 0.1479 → **0.8329** | 0.8301 | 0.0003 → 0.0030 |
| `feat_auto_ap` | `Z(DELTA(LOG(mv+1e-12),20) - DELTA(MEAN(LOG(A+1e-12),20),20))` | `Z(DELTA(LOG(mv+1e-12),20) - DELTA(LOG(MEAN(A+1e-12,20)),20))` | 0.0130 → **0.0473** | 0.0438 | 0.0001 → 0.0000 |
| `feat_amt_attn_diff` | 第三项分母 `SUM(ABS(DELTA(c,1)),20)` | 第三项分母 `STD(DELTA(c,1),20)` | 0.0633 → **0.1526** | 0.1070 | 0.0002 → 0.0003 |

> 所有覆盖均在 20261215/16/17/18 四日上**逐日均优于**原 V5 文档公式。

## 4. 校准后多日均值（预测/合并口径）

| 指标 | 多日校准前 | 多日校准后 |
|---|---:|---:|
| 340 列平均 exact | 0.7134 | **0.7138** |
| 340 列平均 abs<0.005 | 0.8825 | **0.8908** |
| 平均 exact≥99% 列 | 219 | 219 |
| 平均 abs<0.005≥99% 列 | 272 | 273 |

> 注：多日均值与 20261218 单日数值不可直接相加/对比；单日重建后的核对结果见
> `docs/factor_dictionary自建核对报告_20261222.md`。

## 5. 多日比较暴露的剩余问题

1. **Z / R 类列的官方截面统计口径仍有微小差异**
   - 例：`feat_snr_l3` 在 20261215 逐行 exact=1.0；20261216~18 呈仿射关系（corr=1.0、残差 ~1e-8）但标准化的 mean/sd 差约 1e-4，导致 exact≈0。
   - `feat_tsnt_ts` / `feat_rev_freq_opt` 等 Z(IF(...)) 列在 20261218 与官方接近，但 15~17 日有相同量级的整体仿射偏移；说明官方因子引擎的截面计算 universe / 缺失值参与方式与本地面板有细微差别。
2. **R 类排名次序细微差异**
   - `feat_ratf_rf` 已定位为 `R(-MEAN(turn,20))`（去掉 STD 分母），但官方排名与本地排名仍有约 0.2% 位次漂移，说明官方 `turn` / 排名 universe 与本地 `v/circulating_capital` 面板在少数标的或统计细节上仍有差异。
3. **剩余低一致列**（多日均 abs<0.005 最低）：
   - `feat_vol_valley_ma21`、`feat_lg_mix`、`feat_yunyue_cai_ma21`、`f13_0439`、`JQ110_ARBR`、`feat_pkir_pk`、`feat_med_mean_skew_ma21`、`a158_RSV30/60`、`feat_rvsb_rv`、`feat_hgat_tech`、`f13_0667`、`feat_dspo_sr` 等。
   - 其中 `feat_hgat_tech`、`feat_dspo_sr` 等 corr 已 ≥0.995，主要受 Z/rank 统计口径影响；`a158_RSV30/60`、`feat_lg_mix`、`feat_yunyue_cai_ma21` 等仍存在公式结构差异，需要继续反推。

## 6. 复现命令

```bash
python tools/ashare_daily/validate_factor_dictionary_multiday.py \
  --dates 20261215,20261216,20261217,20261218 \
  --out-json temp/fd_multiday_validate.json \
  --out-md temp/fd_multiday_validate.md
```

## 7. 2026-12-23 第二轮多日校准（新增 4 列：去掉 V5 文本中多余的 `/STD` 归一化）

多日对比确认部分列在官方因子引擎中**未执行 V5 文档里的 `/STD(...)` 归一化**，删去后多日相关性接近 1：

| 列 | V5 文档公式中的差异项 | 校准后公式 | 多日均 abs<0.005（前→后） | 最差日 abs<0.005（后） | 多日均 exact（前→后） | 多日均 corr |
|---|---|---|---:|---:|---:|---:|
| `feat_hgat_tech` | 第一项 `Z(MEAN(ret,20)/(STD(ret,60)+1e-12))` | 第一项改为 `Z(MEAN(ret,20))` | 0.0706 → **0.8578** | 0.8196 | 0.0003 → **0.0036** | 0.99996 |
| `feat_arow_bw` | `R(SUM(ret,20) * IF(...) / (STD(ret,20)+1e-12))` | 去掉 `/ (STD(ret,20)+1e-12)` | 0.1220 → **0.9685** | 0.9571 | 0.0033 → **0.0795** | 0.99998 |
| `feat_dfm_nl_score` | `R(SIGN(MEAN(ret,20)) * POWER(ABS(MEAN(ret,20)),2) / (STD(ret,20)+1e-12))` | 去掉 `/ (STD(ret,20)+1e-12)` | 0.4618 → **0.9995** | 0.9979 | 0.0107 → **0.1602** | 1.00000 |
| `feat_med_mean_skew_ma21` | `Z((QTL(ret,60,0.5)-MEAN(ret,60)) / (STD(ret,60)+1e-12))` | 去掉 `/ (STD(ret,60)+1e-12)`，改为 `MEAN(Z(QTL(ret,60,0.5)-MEAN(ret,60)),21)` | 0.0310 → **0.1149** | 0.1130 | 0.0000 → 0.0001 | 0.99980 |

校准后 4 日均值（相对第一轮后）：

| 指标 | 第一轮后 | 第二轮后 |
|---|---:|---:|
| 340 列平均 exact | 0.7138 | **0.7145** |
| 340 列平均 abs<0.005 | 0.8908 | **0.8975** |
| 平均 abs<0.005≥99% 列 | 273 | **274** |
| 平均 exact≥99% 列 | 219 | 219 |

剩余最低列（多日均 abs<0.005）：`feat_vol_valley_ma21`(0.006)、`feat_lg_mix`(0.010)、`feat_yunyue_cai_ma21`(0.010)、`f13_0439`(0.024)、`JQ110_ARBR`(0.026)、`feat_pkir_pk`(0.027)、`a158_RSV30`(0.040)、`feat_auto_ap`(0.047)、`feat_rvsb_rv`(0.049)、`f13_0667`(0.078)、`feat_dspo_sr`(0.089)、`feat_med_mean_skew_ma21`(0.115)、`feat_eifa_01`(0.115)、`a158_RSV60`(0.118)、`feat_ieph_ie`(0.129)、`f13_0291`(0.137)、`f13_0550`(0.140)、`feat_hml_ratio_ma21`(0.147)、`feat_amt_attn_diff`(0.153)、`feat_wq_a045`(0.154)、`feat_esg_ddrec`(0.176)、`f13_0670`(0.191)。

## 8. 2026-12-23 第三轮多日校准（新增 3 列）

| 列 | V5 文档公式中的差异项 | 校准后公式 | 多日均 abs<0.005（前→后） | 最差日 abs<0.005（后） | 多日均 exact（前→后） | 多日均 corr |
|---|---|---|---:|---:|---:|---:|
| `feat_aevl_ae` | `R(SUM(ret,20)/(STD(ret,20)+1e-12)) * R(MEAN(A,5)/(MEAN(A,20)+1e-12))` | 第一项去掉 `/ (STD(ret,20)+1e-12)`，改为 `R(SUM(ret,20)) * R(MEAN(A,5)/(MEAN(A,20)+1e-12))` | 0.2821 → **0.9910** | 0.9764 | 0.0038 → **0.0587** | 0.99999 |
| `f13_0534` | beta 分母 `STD(bench_ret,20) * STD(bench_ret,20)` | beta 分母只保留一个 `STD(bench_ret,20)` | 0.3330 → **1.0000** | 1.0000 | 0.0015 → **0.0358** | 0.99985 |
| `feat_liq_beta_amt` | `COV(ABS(ret), A/(adv20+1e-12),60) / (STD(A/(adv20+1e-12),60)+1e-12)` | 去掉末尾 `/ (STD(...)+1e-12)` | 0.4787 → **0.9094** | 0.9081 | 0.0002 → **0.0016** | 0.97323 |

第三轮后 4 日合并指标：

| 指标 | 第一轮后 | 第二轮后 | 第三轮后 |
|---|---:|---:|---:|
| 340 列平均 exact | 0.7138 | 0.7145 | **0.7147** |
| 340 列平均 abs<0.005 | 0.8908 | 0.8975 | **0.9028** |
| avg abs<0.005≥99% 列 | 273 | 274 | **276** |
| avg exact≥99% 列 | 219 | 219 | 219 |
