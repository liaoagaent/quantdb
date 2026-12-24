# factor_dictionary 校准交接（2026-12-24 夜）

## 当前状态

- 分支：`my-dev`
- 最新已落地提交：见 `git log -1`（本轮新增 CORR 常量输入兜底，本地提交未 push）
- 20261218 参考快照已同步到 `data/ashare_build/reference/6_ml_datasets/factor_dictionary/dt=20261218/data.parquet`
- 工作区应保持干净

## 本轮已完成

### 1. 15 日对比（20261130~20261218）

- 校验 JSON：`temp/factor_dictionary_validate_round28_15d.json`
- 旧基线：`temp/factor_dictionary_validate_0718.json` + `temp/factor_dictionary_validate_1130_1204.json`
- 15 日整体：`mean_exact` 0.9532 → **0.9619**，`mean_close5e3` 保持 0.9821，340 列无回退
- 改善 6 列：
  - `feat_sfag_sf`: 15/15 日 exact=1.0
  - `feat_yyc_step_ma21`: 15/15 日 exact=1.0
  - `feat_nac_diff_ma21`: 15/15 日 exact=1.0
  - `feat_amt_attn_diff`: 15/15 日 exact=1.0
  - `feat_snr_l3`: 14/15 日 exact=1.0，仅 20261215 exact=0.004
  - `Alpha191_179`: 平均 exact 0.237→0.522；12/15~18 日 0.9981/0.9985/0.9987/0.9998

### 2. 单日 round28（20261218）

- 构建命令：
  `$env:PYTHONPATH="tools\ashare_daily;."; .venv\Scripts\python.exe -u -m ashare_daily.factor_dictionary --date 20261218 --workers 8 --cache-size 16 --out-root temp\fd_test_round28`
- 校验 JSON：`temp/factor_dictionary_validate_round28_single.json`
- `extra_exact_mean`: 0.9778 → **0.9913**
- exact>=0.99：330 → **335 / 340**；close>=0.99：338 / 340
- 剩余 `exact<0.9999` **11 列**：
  - `feat_vol_ridge_cnt` ex=0.0263 close=1.0 max=3.0e-4
  - `feat_wq_a045` ex=0.0481 close=0.445 max=0.429
  - `feat_vol_ac1_b3` ex=0.0685 close=0.832 max=0.0225
  - `feat_wq_a029` ex=0.958 close=1.0 max=8.96e-4
  - `feat_wq_a015` ex=0.9693 close=0.9998 max=0.00627
  - `f13_0221` ex=0.9956 close=0.9967 max=0.0774
  - `Alpha191_074` ex=0.9962 close=1.0 max=1.79e-4
  - `Alpha191_036` ex=0.9969 close=1.0 max=1.79e-4
  - `feat_chip_prt` ex=0.9994 close=0.9994 max=0.0209
  - `Alpha191_179` ex=0.9998 close=1.0 max=1.41e-4
  - `feat_vol_valley_ma21` ex=0.9998 close=1.0 max=2.38e-5

## 本轮代码改动（已提交）

文件：`tools/ashare_daily/ashare_daily/factor_expr_np.py`

新增 `_const_input_corr_fallback`，在 `_stable_pair_rolling` 的 corr 路径返回前调用（覆盖 4..10 平移核和 pandas 长窗）：

- 触发条件（经验规则，15 日 340 列验证无回退）：
  - x 侧常量且值 == 0，且有限样本数 >= min_periods；
  - y 侧常量且值 == 0，且 (x 有任意有限样本 或 w<=4)；
  - x 侧常量且值 != 0，仅当 w >= 30；
- 作用：把窗口相关性从 NaN 补成 0.0，模拟官方对停牌/零成交/常量序列的 CORR=0 语义。
- 注意：`w>=30` 和 `w<=4` 是为了避开两个已确认不能触发的官方行为：
  - `CORR(SUM(l*0.35+vwap*0.65,20), MEAN(v,40), 7)`（Alpha191_074）：x 全 NaN、y=MEAN(v,40)=0、w=7，官方不补 0；
  - `CORR(c,log_vol,20)`（feat_d3_combo_cs_z）：x=c 非零常量、w=20，官方不补 0；
  - 而 `CORR(vwap,v,4)`（Alpha191_179）：x 全 NaN、y=v=0、w=4，官方要补 0；
  - `CORR(c,log_vol,60)`（feat_snr_l3）：x=c 非零常量、w=60，官方要补 0。
  这套规则目前是经验性的，后续应继续从官方算子语义层面确认。

## 关键背景发现（见 temp/fd_15day_findings.md / temp/fd_0718_findings.md）

1. **截面 universe 分界**：11/30~12/17 官方 Z/R 样本量 N_o=5587~5591（≈active_v + 6~9 个零样本）；**20261218 跳为 5733**（=ever_ret，排除 301639.SZ/920097.BJ）。`feat_vol_ridge_cnt` 在 11/30~12/17 用 `active_v+k 零样本` 重排 R 可 exact=1.0/maxdiff=0，12/18 用 ever_ret=5733 重排也可 exact=1.0。
2. **20261105 疑似官方数据/版本分界日**：feat_gbsk_sk 在 10 月 maxdiff 可达 1~6，11/05 后骤降；feat_nac_diff_ma21 的 21 日滚动均值污染区间反推最后异常日约 11/05；688759.SH 官方 risk_fac_liquidity 在 11/05~12/08 变 NaN。
3. **feat_wq_a015 残差机制**：输出以 1/N≈1.79e-4（一档 rank step）成块平移；12/03 exact 崩到 0.094；敏感标的为连续涨停高价股（688019/688025/688072/688256/688498/688808 等，R(h) 3 日几乎不变导致 CORR 病态）和停牌零成交股（600180/688121/688496 等，R(h) 最低 rank 常量）。w=3 多种 CORR 内核/并列法/float32 均无解。
4. **feat_snr_l3 12/15 异常**：官方 Z 矩比旧实现多 1 个零样本的日期除 12/15 外都成立；12/15 688496.SH 的 c 仍为常量（60 窗 56 个有限值 0.58175），但官方 k=0；同时 001381.SZ 当日刚达到 CORR(60) 最小样本变有限（非导出/导出需再核实）。688496 本地原始表只到 20261210，官方内部数据可能不同。
5. **Z 矩实证**：feat_sfag_sf / feat_snr_l3 的官方 Z 矩严格等于“旧实现有限 raw 值 + k 个精确 0 样本”，k 随日期和公式变化（sfag 11/30~12/09 k=3，12/10~12/17 k=2，12/18 k=1；snr 12/10 起多为 k=1）。
6. **Alpha191_036/074/179 的 1 档 rank 差**：外层面板中有非导出标的（如 920023.BJ 的 R(vwap) 近似常量 1/N_t、920640.BJ）排名变化导致导出标的一整块 rank +1；属于外层 R 样本/排序边界问题。
7. **官方 230 base 列是 2%/98% 截面缩尾后的特征**（clip 后与我们的原始变量 100% 一致），公式引擎使用未缩尾原始变量；不要拿 base 列反推公式输入。
8. 其他已知：f13_0121/0123/1244/1245 的 nan_mismatch 是近年新股基本面（本地估值表 NaN、官方 07~17 有值、18 日归零）；feat_d1_idio_to_vol_r2_rank 约 19 个标的历史 rank 在 18 日跳变；688759.SH 官方 d1/risk 在 12/08 前 NaN、12/09 恢复。

## 下一步建议

1. 继续解剩余 11 列，优先顺序：
   - `feat_wq_a045` / `feat_vol_ac1_b3` / `feat_wq_a015` / `feat_wq_a029`：rank/CORR 嵌套与病态窗口；
   - `Alpha191_036` / `Alpha191_074`：非导出标的排名边界（可参考 920023.BJ 案例）；
   - `f13_0221` / `feat_chip_prt`：`c > MEAN(c,w)` 精确 tie 的 1 ULP 判定（试过 Kahan/pandas/prefix/Bottleneck 等，无单一最优）；
   - `feat_vol_valley_ma21`：2 行差 2.38e-5，疑 TSRANK/均值边界；
   - `feat_vol_ridge_cnt`：18 日改 ever_ret 排序即可 exact，但 11/30~12/17 官方口径是 active+k，需确定是否可统一/是否属于快照版本差异；
   - `feat_snr_l3` 12/15 单日：需定位官方真实零样本来源（可能不是 688496，而是官方 universe 中额外标的，或 688496 数据差异）。
2. 检查 `_const_input_corr_fallback` 的经验条件 `w>=30`/`w<=4` 是否有更本质的官方算子规则（可继续用 `temp/qz_0.12.1` 的 quantzone kernels 做对照；`k_cs_zscore` 为 nanmean/nanstd ddof=1，`k_correlation` 对全常量/无配对窗口返回 NaN）。
3. 更新 `temp/fd_make_audit_table.py` 指向 round28 单日 JSON，重新生成 `docs/factor_dictionary官方字段对照表_20261224.md/.csv`（当前仍是 round26 状态）。
4. push / 远程部署前先向用户确认 SSH 目标与项目目录；部署后重启 `quantmind celery-worker celery-beat`。

## 常用校验命令

```powershell
# 单日构建
$env:PYTHONPATH="tools\ashare_daily;."
.venv\Scripts\python.exe -u -m ashare_daily.factor_dictionary --date 20261218 --workers 8 --cache-size 16 --out-root temp\fd_test_roundNN

# 单日校验
.venv\Scripts\python.exe tools\ashare_daily\validate_factor_dictionary.py `
  --src temp\fd_test_round28\factor_dictionary\dt=20261218\data.parquet `
  --out-json temp\factor_dictionary_validate_round28_single.json `
  --out-md temp\fd_report_round28_single.md

# 多日校验（默认 4 日或显式 15 日）
.venv\Scripts\python.exe tools\ashare_daily\validate_factor_dictionary_multiday.py `
  --dates 20261130,20261201,20261202,20261203,20261204,20261207,20261208,20261209,20261210,20261211,20261214,20261215,20261216,20261217,20261218 `
  --out-json temp\factor_dictionary_validate_round28_15d.json `
  --out-md temp\fd_multiday_validate_round28_15d.md
```
