# factor_dictionary 官方字段定义对照表（2026-12-24）

- 文档来源：<https://www.quantdb.cn/docs/factors-fields.html>（`factors.html` 的字段详情专用页；本地快照 `temp/quantdb_factors_fields.html`）
- 校验使用 20261218 官方分区与 round33 影子输出，详见 `temp/factor_dictionary_validate_round33.json`。下文 exact 指绝对误差 < 1e-5 的比例。
- 全量 571 列逐列明细（含文档公式、V5 基准公式、生效公式、Override 类型、残差指标）：同目录 `factor_dictionary官方字段对照表_20261224.csv`

## 1. 覆盖与一致性总览

| 检查项 | 结果 |
|---|---|
| 官方文档覆盖列名 | **563/571** 列有公式（8 列为键/原始 OHLCV，无公式）；列名集合与 `_fd_columns()` 完全一致 |
| 代码 `V5_FIELDS` 基准公式 vs 文档 | **571/571 完全一致**（逐字符归一空白后无差异） |
| 代码生效公式 vs 文档 | **450/571 一致**（含 8 个空公式列）；其余 **121** 列均来自显式 `COLUMN_FORMULA_OVERRIDES`，无未登记差异 |
| Override 构成 | 纯 `+1e-12→+1` **115** 列；其余 **6** 列见第 2 节 |
| 列来源构成 | 键/原始 OHLCV 8 列；基础因子 223 列；公式扩展列 340 列 |
| 公式扩展列校验 | **339/340** 列所有可比行误差 < 1e-5，**340/340** 列所有可比行误差 < 0.005，空值错位 0 处 |

## 2. Override 中非纯 `+1e-12→+1` 的 6 列

| 列名 | 文档公式 | 生效公式 | Override 类型/原因 | 快照 exact / close5e3 / maxdiff |
|---|---|---|---|---|
| `a158_RSV30` | `($close-Min($low, 30))/(Max($high, 30)-Min($low, 30)+1e-12)` | `(c - MIN(l, 30)) / (MAX(h, 30) - MIN(l, 30) + 1)` | alias+smoothing_1e-12_to_1：变量别名 $close/$low/$high→c/l/h，Min/Max→MIN/MAX，同时 +1e-12→+1 | 1.0 / 1.0 / 0.0 |
| `a158_RSV60` | `($close-Min($low, 60))/(Max($high, 60)-Min($low, 60)+1e-12)` | `(c - MIN(l, 60)) / (MAX(h, 60) - MIN(l, 60) + 1)` | alias+smoothing_1e-12_to_1：变量别名 $close/$low/$high→c/l/h，Min/Max→MIN/MAX，同时 +1e-12→+1 | 1.0 / 1.0 / 0.0 |
| `f13_0534` | `SQRT(DECAY(POWER(((ret - MEAN(ret, 20)) - (COV(ret, bench_ret, 20) / (STD(bench_ret, 20) * STD(bench_ret, 20) + 1e-12)) * (bench_ret - MEAN(bench_ret, 20))), 2), 20))` | `SQRT(DECAY(POWER(((ret - MEAN(ret, 20)) - (COV(ret, bench_ret, 20) / (STD(bench_ret, 20) + 1)) * (bench_ret - MEAN(bench_ret, 20))), 2), 20))` | semantic_formula_override：分母从 STD(bench_ret,20)*STD(bench_ret,20)+1e-12 改为 STD(bench_ret,20)+1；官方快照验证生效公式 exact=1.0 | 1.0 / 1.0 / 9.201467037200928e-07 |
| `feat_hml_ratio_ma21` | `MEAN((c - MIN(l, 60)) / (MAX(h, 60) - MIN(l, 60) + 1e-12) * v / (MEAN(v, 60) + 1e-12), 21)` | `MEAN((c - MIN(l, 60)) / (MAX(h, 60) - MIN(l, 60) + 1) * v / (MEAN(v, 60) + 1e-12), 21)` | partial_smoothing_1e-12_to_1：第一个 +1e-12→+1，第二个保留 +1e-12 | 1.0 / 1.0 / 2.0265579223632812e-06 |
| `feat_liq_beta_amt` | `COV(ABS(ret), A / (adv20 + 1e-12), 60) / (STD(A / (adv20 + 1e-12), 60) + 1e-12)` | `COV(ABS(ret), A / (MEAN(A, 20) + 1), 60) / (STD(A / (MEAN(A, 20) + 1), 60) + 1)` | alias_adv20+smoothing_1e-12_to_1：adv20→MEAN(A,20) 等价展开，且 +1e-12→+1 | 1.0 / 1.0 / 0.0 |
| `gtja_023` | `SMA((CLOSE>DELAY(CLOSE,1)?STD(CLOSE:20),0),20,1)/(SMA((CLOSE>DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1)+SMA((CLOSE<=DELAY(CLOSE,1)?STD(CLOSE,20):0),20,1))*100` | `SMA(IF(CLOSE>DELAY(CLOSE,1), STD(CLOSE,20), 0),20,1) / (SMA(IF(CLOSE>DELAY(CLOSE,1), STD(CLOSE,20), 0),20,1) + SMA(IF(CLOSE<=DELAY(CLOSE,1), STD(CLOSE,20), 0),20,1))*100` | syntax_fix_to_IF：文档中含 STD(CLOSE:20) 笔误和似三元语法，代码用 IF(...) 修正并保持原意 | 1.0 / 1.0 / 0.0 |

> 纯 `+1e-12→+1` 的 115 列名单：`JQ110_ARBR`、`JQ110_ROC_120`、`JQ110_VROC_06`、`VOLUME11`、`VOLUME13`、`VOLUME14`、`VOLUME15`、`VOLUME16`、`VOLUME17`、`VOLUME18`、`VOLUME19`、`VOLUME20`、`VOLUME21`、`VOLUME22`、`VOLUME23`、`VOLUME24`、`VOLUME25`、`VOLUME27`、`VOLUME29`、`VOLUME30`、`VOLUME31`、`VOLUME33`、`VOLUME35`、`VOLUME38`、`VOLUME4`、`VOLUME40`、`VOLUME42`、`VOLUME48`、`VOLUME50`、`VOLUME52`、`VOLUME54`、`VOLUME56`、`VOLUME58`、`VOLUME7`、`VOLUME8`、`VOLUME9`、`a158_VMA10`、`a158_VMA60`、`a158_VSTD30`、`a158_VSTD60`、`a158_WVMA20`、`a158_WVMA30`、`f13_0121`、`f13_0233`、`f13_0291`、`f13_0310`、`f13_0317`、`f13_0350`、`f13_0394`、`f13_0439`、`f13_0502`、`f13_0539`、`f13_0550`、`f13_0667`、`f13_0669`、`f13_0670`、`f13_0698`、`f13_1202`、`f13_1245`、`feat_abnr_ab`、`feat_aevl_ae`、`feat_aevl_vl`、`feat_afrg_rg`、`feat_alev_al`、`feat_amt_attn_diff`、`feat_anar_disp`、`feat_arow_bw`、`feat_asrf_01`、`feat_attn_abn_ret_ma21`、`feat_auto_ap`、`feat_cmic_cl`、`feat_d1_dazzling_vol_rank`、`feat_d2_dazzling_vol_std21`、`feat_day_rt_ai`、`feat_dfm_nl_score`、`feat_diff_beta3`、`feat_dpls_dp`、`feat_dspo_sr`、`feat_dstd_amt_ma21`、`feat_eifa_01`、`feat_emmt_em`、`feat_erupt_int_ma21`、`feat_esg_ddrec`、`feat_gbsk_sk`、`feat_hgat_tech`、`feat_hivol_ret_std21`、`feat_ieph_ie`、`feat_jason_o`、`feat_jason_o_ma21`、`feat_lg_mix`、`feat_loser_pretom`、`feat_med_mean_skew_ma21`、`feat_mesf_sf`、`feat_mom_nonpretom`、`feat_nhtm_nh`、`feat_noise_skew`、`feat_noise_skew_ma21`、`feat_patv_mean`、`feat_patv_mean_ma21`、`feat_pidx_pi`、`feat_pkir_pk`、`feat_prefer_sigma`、`feat_qtcn_tcn`、`feat_qtfm_at`、`feat_ratf_rf`、`feat_rvsb_rv`、`feat_sm_s20_share`、`feat_stmm_st`、`feat_trend_share_ma21`、`feat_twcr_cr`、`feat_va_mmd`、`feat_vol_bin_ent_proxy`、`feat_vol_inflect`、`feat_vol_valley_ma21`、`feat_yunyue_cai_ma21`

## 3. 20261218 最后 4 列的复核结果

5,218 个标的中，230 个基础列（含日期）与官方逐值一致。340 个公式列共 1,771,898 对有效值，其中 24 对的绝对误差达到 1e-5，均在 `feat_wq_a015`。表中使用落盘后的 float32 值。

| 列名 | 可比行 | 误差 ≥ 1e-5 的行数 | exact | 最大绝对误差 |
|---|---:|---:|---:|---:|
| `feat_wq_a045` | 5216 | 0 | 1.0 | 0 |
| `feat_wq_a015` | 5218 | 24 | 0.9954 | 0.003403842 |
| `feat_wq_a029` | 5217 | 0 | 1.0 | 0 |
| `Alpha191_179` | 5215 | 0 | 1.0 | 0 |

有 19 行的三日窗口中最高价排名不变，另 5 行的相关系数与邻值相差不到 1.62×10⁻¹¹，最终各差一位。逐日排名和相关系数保存在本地 `temp/fd33_a015_residuals.csv`。历史股票池的适用范围见[校准交接](factor_dictionary校准交接_20261224.md)。

## 4. 结论

- 官方字段页的 571 列**公式条目完整**，且我方 `V5_FIELDS` 基准定义与官方文档 **571/571 文本一致**，不存在公式漏抄/多抄。
- 生效公式的 121 处差异全部是仓库中显式登记的 `COLUMN_FORMULA_OVERRIDES`：115 处统一把 `+1e-12` 平滑常数改成 `+1`；另外 5 处为语法/别名/局部平滑修正；1 处 `f13_0534` 为语义覆盖，但官方 20261218 快照对生效公式验证 exact=1.0（maxdiff 9.2e-7），说明文档公式本身与历史快照不一致，保留代码覆盖。
- 本轮修复 `AR`/`BR`/`BOLL_DN` 的滚动最小样本数：由满窗 `n` 改为官方通用半窗 `floor(n/2)+1`，`JQ110_AR/ARBR/BR/boll_down` 共 4 列由 `nan_mismatch=1` 变为 `exact=1.0 / close5e3=1.0 / maxdiff=0 / nan_mismatch=0`（四日均一致），且 `TDXGS_AR_26/BR_26` 无回归。
- 本轮继续修复 `CCI`：去掉算子内部人为添加的 `+1e-12`（官方公式为 `(TYP-MA)/(0.015*AVEDEV)`，无 epsilon），`JQ110_CCI_010` 由 exact 0.9990 / maxdiff 1.53e-5 变为 **exact=1.0 / close=1.0 / maxdiff=0 / nan_mismatch=0**（四日均一致）。
- 本轮继续修复 `DECAY`：权重改为未预归一化的整数 `1..w`，再除以有效权重和，`Alpha191_035` 四日 exact 0.9994/0.9996/0.9992/0.9992 → **1.0000**，maxdiff 0.000179→0，其他列无回归。
- round32 将交易日缓存与自然日计算窗口分开，保留对历史起点敏感的滚动状态。成交量自相关、量峰计数、两列均线条件因子和 Alpha191_036/074 在 20261218 通过严格检查。多日结果和旧版股票池差异见 [校准交接](factor_dictionary校准交接_20261224.md)。
