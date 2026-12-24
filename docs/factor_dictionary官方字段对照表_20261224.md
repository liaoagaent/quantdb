# factor_dictionary 官方字段定义对照表（2026-12-24）

- 文档来源：<https://www.quantdb.cn/docs/factors-fields.html>（`factors.html` 的字段详情专用页；本地快照 `temp/quantdb_factors_fields.html`）
- 校验快照：`temp/factor_dictionary_validate_round22.json`（对应优化后的 20261218 快照；与 round21 逐位一致）
- 全量 571 列逐列明细（含文档公式、V5 基准公式、生效公式、Override 类型、残差指标）：同目录 `factor_dictionary官方字段对照表_20261224.csv`

## 1. 覆盖与一致性总览

| 检查项 | 结果 |
|---|---|
| 官方文档覆盖列名 | **563/571** 列有公式（8 列为键/原始 OHLCV，无公式）；列名集合与 `_fd_columns()` 完全一致 |
| 代码 `V5_FIELDS` 基准公式 vs 文档 | **571/571 完全一致**（逐字符归一空白后无差异） |
| 代码生效公式 vs 文档 | **450/571 一致**（含 8 个空公式列）；其余 **121** 列均来自显式 `COLUMN_FORMULA_OVERRIDES`，无未登记差异 |
| Override 构成 | 纯 `+1e-12→+1` **115** 列；其余 **6** 列见第 2 节 |
| 列来源构成 | 键/原始 OHLCV 8 列；基础因子 223 列；公式扩展列 340 列 |
| 公式扩展列校验 | 完全匹配（exact=1.0 且 nan_mismatch=0） **319** 列；存在差异 **21** 列 = exact<1.0 **17** 列 + exact=1.0 但 nan_mismatch=1 **4** 列；其中 close5e3<0.99 为 2 列 |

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

## 3. 剩余存在差异的 21 列（17 列 exact<1.0 + 4 列 NaN 位置 1 处不一致）

| 列名 | 校验状态 | 分类/中文名 | 官方文档公式 | 生效公式 | Override类型 | exact | close5e3 | maxdiff | nan_mismatch |
|---|---|---|---|---|---|---:|---:|---:|---:|
| `feat_wq_a045` | 非完全匹配(close5e3<0.99) | 日频量价-相关性-wq_a045 | `-1.0 * R(MEAN(REF(c, 5), 20)) * CORR(c, v, 2) * R(CORR(SUM(c, 5), SUM(c, 20), 2))` | `-1.0 * R(MEAN(REF(c, 5), 20)) * CORR(c, v, 2) * R(CORR(SUM(c, 5), SUM(c, 20), 2))` | 无 | 0.0481 | 0.445 | 0.4286242723464966 | 0 |
| `feat_vol_ac1_b3` | 非完全匹配(close5e3<0.99) | 日频量价-相关性-vol_ac1_b3 | `R(CORR(SIGN(DELTA(v, 1)), REF(SIGN(DELTA(v, 1)), 1), 60))` | `R(CORR(SIGN(DELTA(v, 1)), REF(SIGN(DELTA(v, 1)), 1), 60))` | 无 | 0.0685 | 0.832 | 0.02249908447265625 | 0 |
| `f13_0221` | 非完全匹配(exact<1.0) | 均线条件收益 | `SUM(IF(c > MEAN(c, 20), ret, 0), 60)` | `SUM(IF(c > MEAN(c, 20), ret, 0), 60)` | 无 | 0.9956 | 0.9967 | 0.07739938795566559 | 0 |
| `feat_chip_prt` | 非完全匹配(exact<1.0) | 获利盘比例 | `SUM(IF(c > MEAN(c, 60), v, 0), 60) / (SUM(v, 60) + 1e-12)` | `SUM(IF(c > MEAN(c, 60), v, 0), 60) / (SUM(v, 60) + 1e-12)` | 无 | 0.9994 | 0.9994 | 0.020869269967079163 | 0 |
| `feat_wq_a015` | 非完全匹配(exact<1.0) | 日频量价-相关性-wq_a015 | `-1.0 * SUM(R(CORR(R(h), R(v), 3)), 3)` | `-1.0 * SUM(R(CORR(R(h), R(v), 3)), 3)` | 无 | 0.9693 | 0.9998 | 0.006270110607147217 | 0 |
| `feat_sfag_sf` | 非完全匹配(exact<1.0) | 其他-相关性-sfag_sf | `Z(-1 * CORR(ret, log_vol, 10))` | `Z(-1 * CORR(ret, log_vol, 10))` | 无 | 0.0 | 1.0 | 0.00021839141845703125 | 0 |
| `feat_snr_l3` | 非完全匹配(exact<1.0) | 其他-相关性-snr_l3 | `Z(CORR(c, log_vol, 60))` | `Z(CORR(c, log_vol, 60))` | 无 | 0.0 | 1.0 | 0.00020694732666015625 | 0 |
| `feat_yyc_step_ma21` | 非完全匹配(exact<1.0) | 日频量价-相关性-yyc_step_ma21 | `MEAN(Z(CORR(ret, log_vol, 20)), 21)` | `MEAN(Z(CORR(ret, log_vol, 20)), 21)` | 无 | 0.0 | 1.0 | 0.0006763935089111328 | 0 |
| `feat_vol_ridge_cnt` | 非完全匹配(exact<1.0) | 日频量价-均值-vol_ridge_cnt | `R(SUM(IF(AND(v / (MEAN(v, 20) + 1e-12) > 1, REF(v, 1) / (MEAN(v, 20) + 1e-12) > 1), 1, 0), 20))` | `R(SUM(IF(AND(v / (MEAN(v, 20) + 1e-12) > 1, REF(v, 1) / (MEAN(v, 20) + 1e-12) > 1), 1, 0), 20))` | 无 | 0.0263 | 1.0 | 0.0003015249967575073 | 0 |
| `Alpha191_179` | 非完全匹配(exact<1.0) | Alpha191_179 | `R(CORR(vwap, v, 4)) * R(CORR(R(l), R(MEAN(v, 50)), 12))` | `R(CORR(vwap, v, 4)) * R(CORR(R(l), R(MEAN(v, 50)), 12))` | 无 | 0.1149 | 1.0 | 0.0005019605159759521 | 0 |
| `feat_nac_diff_ma21` | 非完全匹配(exact<1.0) | 日频量价-相关性-nac_diff_ma21 | `MEAN(Z(CORR(ret, REF(ret, 1), 20) - CORR(v, REF(v, 1), 20)), 21)` | `MEAN(Z(CORR(ret, REF(ret, 1), 20) - CORR(v, REF(v, 1), 20)), 21)` | 无 | 0.287 | 1.0 | 6.115436553955078e-05 | 0 |
| `feat_wq_a029` | 非完全匹配(exact<1.0) | 日频量价-时序排名-wq_a029 | `MIN(R(R(SCALE(LOG(SUM(R(R(-R(DELTA(c, 5)))), 2))))), 5) + TSRANK(REF((-ret), 6), 5)` | `MIN(R(R(SCALE(LOG(SUM(R(R(-R(DELTA(c, 5)))), 2))))), 5) + TSRANK(REF((-ret), 6), 5)` | 无 | 0.958 | 1.0 | 0.0008959174156188965 | 0 |
| `Alpha191_074` | 非完全匹配(exact<1.0) | Alpha191_74 | `R(CORR(SUM(l * 0.35 + vwap * 0.65, 20), MEAN(v, 40), 7)) + R(CORR(R(vwap), R(v), 6))` | `R(CORR(SUM(l * 0.35 + vwap * 0.65, 20), MEAN(v, 40), 7)) + R(CORR(R(vwap), R(v), 6))` | 无 | 0.9962 | 1.0 | 0.00017940998077392578 | 0 |
| `Alpha191_036` | 非完全匹配(exact<1.0) | Alpha191_36 | `R(SUM(CORR(R(v), R(vwap), 6), 2))` | `R(SUM(CORR(R(v), R(vwap), 6), 2))` | 无 | 0.9969 | 1.0 | 0.0001793503761291504 | 0 |
| `JQ110_CCI_010` | 非完全匹配(exact<1.0) | JQ110 CCI_010 MOMENTUM | `CCI($close, $high, $low, 10)` | `CCI($close, $high, $low, 10)` | 无 | 0.999 | 1.0 | 1.52587890625e-05 | 0 |
| `Alpha191_035` | 非完全匹配(exact<1.0) | Alpha191_35 | `MIN2(R(DECAY(DELTA(o, 1), 15)), -DECAY(CORR(o, v, 17), 7))` | `MIN2(R(DECAY(DELTA(o, 1), 15)), -DECAY(CORR(o, v, 17), 7))` | 无 | 0.9994 | 1.0 | 0.00017911195755004883 | 0 |
| `feat_vol_valley_ma21` | 非完全匹配(exact<1.0) | 日频量价-时序排名-vol_valley_ma21 | `MEAN(0.25 * (CORR(A / (MEAN(A, 20) + 1e-12), v / (MEAN(v, 20) + 1e-12), 20) + TSRANK(STD(ret, 20), 250) + MEAN(IF(STD(ret, 20) > MEAN(STD(ret, 20), 60), ret, 0), 20) + (h - l) / (MEAN(A, 20) / (MEAN(v, 20) + 1e-12) + 1e-12)), 21)` | `MEAN(0.25 * (CORR(A / (MEAN(A, 20) + 1), v / (MEAN(v, 20) + 1), 20) + TSRANK(STD(ret, 20), 250) + MEAN(IF(STD(ret, 20) > MEAN(STD(ret, 20), 60), ret, 0), 20) + (h - l) / (MEAN(A, 20) / (MEAN(v, 20) + 1) + 1)), 21)` | smoothing_1e-12_to_1 | 0.9998 | 1.0 | 2.3812055587768555e-05 | 0 |
| `JQ110_AR` | 数值exact=1.0但NaN位置不一致(nan_mismatch=1) | JQ110 AR EMOTION | `AR($open, $close, $high, $low, 20)` | `AR($open, $close, $high, $low, 20)` | 无 | 1.0 | 1.0 | 0.0 | 1 |
| `JQ110_ARBR` | 数值exact=1.0但NaN位置不一致(nan_mismatch=1) | JQ110 ARBR EMOTION | `AR($open,$close,$high,$low,20)/(BR($open,$close,$high,$low,20)+1e-12)` | `AR($open,$close,$high,$low,20) / (BR($open,$close,$high,$low,20) + 1)` | smoothing_1e-12_to_1 | 1.0 | 1.0 | 0.0 | 1 |
| `JQ110_BR` | 数值exact=1.0但NaN位置不一致(nan_mismatch=1) | JQ110 BR EMOTION | `BR($open, $close, $high, $low, 20)` | `BR($open, $close, $high, $low, 20)` | 无 | 1.0 | 1.0 | 0.0 | 1 |
| `JQ110_boll_down` | 数值exact=1.0但NaN位置不一致(nan_mismatch=1) | JQ110 boll_down TECHNICAL | `BOLL_DN($close,20,2.0)/$close-1` | `BOLL_DN($close,20,2.0)/$close-1` | 无 | 1.0 | 1.0 | 0.0 | 1 |

## 4. 结论

- 官方字段页的 571 列**公式条目完整**，且我方 `V5_FIELDS` 基准定义与官方文档 **571/571 文本一致**，不存在公式漏抄/多抄。
- 生效公式的 121 处差异全部是仓库中显式登记的 `COLUMN_FORMULA_OVERRIDES`：115 处统一把 `+1e-12` 平滑常数改成 `+1`；另外 5 处为语法/别名/局部平滑修正；1 处 `f13_0534` 为语义覆盖，但官方 20261218 快照对生效公式验证 exact=1.0（maxdiff 9.2e-7），说明文档公式本身与历史快照不一致，保留代码覆盖。
- 剩余存在差异的 21 列（exact<1.0 的 17 列 + exact=1.0 但 1 处 NaN 位置不一致的 `JQ110_AR/ARBR/BR/boll_down` 4 列）都与官方公式文本无关（公式仍完全一致或仅经过上述已登记变换），已收敛到旧 f500 引擎的浮点 tie/排名、NaN 边界、截面 universe 和均值累加顺序问题。
