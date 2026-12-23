# factor_dictionary 自建快照核对报告（2026-12-22）

- 构建分区：`D:\gitProject\QuantMind\data\ashare_build\reference\6_ml_datasets\factor_dictionary\dt=20261218\data.parquet`
- 官方基准：`D:\gitProject\QuantMind\data\quantdb\6_ml_datasets\factor_dictionary\dt=20261218\data.parquet`
- 行数：src=5218 / ref=5218，symbol 交集 5218
- 列数：570（基础列 230 + 公式扩展列 340）
- 基础列全部 >=99.9% 精确匹配：True（平均 exact=1.0）
- 扩展列平均 exact=0.8199，平均 abs<0.005=0.9723；exact>=0.99 列 257，abs<0.005>=0.99 列 316

## 按因子族汇总

| 族 | 列数 | 可计算 | exact 均值 | abs<0.005 均值 | exact>=0.99 列 | abs<0.005>=0.99 列 |
|---|---:|---:|---:|---:|---:|---:|
| Alpha101_ | 3 | 3 | 0.571 | 0.9999 | 1 | 3 |
| Alpha191_ | 19 | 19 | 0.5668 | 0.933 | 10 | 15 |
| JQ110_ | 20 | 20 | 0.9969 | 0.9999 | 19 | 20 |
| LOW | 7 | 7 | 1.0 | 1.0 | 7 | 7 |
| TDXGS_ | 6 | 6 | 0.9979 | 0.9995 | 5 | 6 |
| VOLUME | 33 | 33 | 0.9983 | 1.0 | 33 | 33 |
| VWAP | 2 | 2 | 1.0 | 1.0 | 2 | 2 |
| a101_ | 2 | 2 | 0.7071 | 1.0 | 1 | 2 |
| a158_ | 45 | 45 | 0.9885 | 1.0 | 43 | 45 |
| f13_ | 32 | 32 | 0.9301 | 0.9979 | 28 | 31 |
| feat_ | 159 | 159 | 0.7057 | 0.9492 | 100 | 140 |
| gtja_ | 8 | 8 | 0.8198 | 0.9994 | 4 | 8 |
| other | 4 | 4 | 1.0 | 1.0 | 4 | 4 |

## 低一致列说明

- 基础 230 个数值列（OHLCV + L1/L2 重叠列）与官方完全对齐。
- 扩展 340 列全部由 V5 公式字典计算（无缺失、无报错）。
- 仍有部分列的 V5 字典公式与官方引擎实现口径不一致（官方值为准），典型如：
  - `feat_asrf_01` 官方值等于 `-STD(ret,60)`（已按核对结果覆盖）；
  - `feat_noise_skew` / `_ma21` 官方未做 `STD^3` 归一化（已覆盖）；
  - `a158_RSV30/60`、`a158_RSV*` 等少数 Alpha158 列、`TSRANK` 族、部分 `f13_*`/`feat_*` 列存在口径差异；
  - `Z` 标准化列的官方截面统计与本地全市场面板存在约 1e-3 量级差异（rows exact 低但 abs 误差很小）。

## 逐列明细（低一致列，exact<0.5 且 abs<0.005<0.5）

| 列 | n | exact | abs<0.005 | rel1e-4 | maxdiff | meddiff | nan_mismatch |
|---|---:|---:|---:|---:|---:|---:|---:|
| feat_vol_valley_ma21 | 5179 | 0.0 | 0.0062 | 0.0002 | 64.55 | 0.206 | 0 |
| feat_auto_ap | 5211 | 0.0002 | 0.0438 | 0.0006 | 11.69 | 0.0684 | 0 |
| feat_amt_attn_diff | 5216 | 0.0002 | 0.107 | 0.0013 | 1.324 | 0.0386 | 0 |
| feat_med_mean_skew_ma21 | 5186 | 0.0 | 0.113 | 0.0006 | 0.5358 | 0.0143 | 28 |
| feat_dftb_fl | 5202 | 0.0002 | 0.1244 | 0.0021 | 3.346 | 0.00748 | 0 |
| feat_wq_a045 | 5055 | 0.0202 | 0.1589 | 0.0014 | 0.4882 | 0.0353 | 161 |
| feat_gbsk_sk | 5197 | 0.0006 | 0.2488 | 0.0042 | 1.087 | 0.0106 | 10 |
| feat_tail_risk | 5208 | 0.0008 | 0.3303 | 0.0073 | 0.08149 | 0.00777 | 7 |

## 2026-12-23 多日核对与 `+1` 常量口径批量校准总结

- 使用 `tools/ashare_daily/validate_factor_dictionary_multiday.py` 在 20261215~18 四日官方快照上完成四轮公式校准，`COLUMN_FORMULA_OVERRIDES` 现共 **56** 列。
- 本轮新增 37 列覆盖，根因是 V5 字段文本把官方实现中的 `+ 1` 数值稳定项写成了 `+ 1e-12`：恢复为 `+ 1` 后 37 列在四日全部显著提升，多列直接达到 exact/abs<0.005 100%（如 `a158_RSV30/60`、`f13_0291/0550/0439/0667/0670`、`JQ110_ARBR`、`JQ110_ROC_120`、`feat_lg_mix`、`feat_eifa_01`、`feat_pkir_pk`、`feat_dspo_sr`、`feat_loser_pretom`、`feat_arow_bw`、`feat_dfm_nl_score`、`feat_hml_ratio_ma21`、`feat_cmic_cl`、`feat_esg_ddrec`、`feat_rvsb_rv` 等）。
- 另外此轮修正了 `f13_0534` 的 beta 分母（`STD*STD → STD`），并保留了 `feat_hgat_tech`、`feat_aevl_ae`、`feat_liq_beta_amt`、`feat_med_mean_skew_ma21` 等去掉多余 `/STD` 的覆盖。
- 最新 20261218 单日重建指标：340 公式列平均 exact **0.8199**、平均 abs<0.005 **0.9723**；exact≥99% 列 **257**、abs<0.005≥99% 列 **316**；230 个基础列仍全部对齐。
- 20261215~18 四日合并指标：平均 exact **0.8142**、平均 abs<0.005 **0.9623**；exact≥99% 列 **251**、abs<0.005≥99% 列 **310**（详见 `docs/factor_dictionary多日核对_20261215_18.md`）。
- 剩余最低列主要集中在：`feat_vol_valley_ma21`、`feat_auto_ap`、`feat_med_mean_skew_ma21`、`feat_amt_attn_diff`、`feat_wq_a045`、`feat_ieph_ie` 以及部分 `Alpha191_*`/Z-R 统计口径列；另有 `feat_tsnt_ts` 等最新日 20261218 已完全对齐、早期日期受固定面板前视影响。
