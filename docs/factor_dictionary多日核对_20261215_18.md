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
