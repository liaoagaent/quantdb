# etf_factors 校准交接（2026-12-27）

基准：官方 `data/quantdb/6_ml_datasets/etf_factors/dt=20261218/data.parquet`
（ModelScope 最新仍为 20261218）。最新校验结果见
`temp/etf_factors_validate.json` 与
`docs/etf_factors自建核对报告_20261222.md`。

## 最新结果（dt=20261218，1749 行）

| 指标 | 基线 20261222 | 第二轮 | 第三轮 | 第四轮（20261228） |
|---|---:|---:|---:|---:|
| 已覆盖特征列 | 247/279 | 247/279 | 277/279 | **279/279** |
| feature exact 均值 | 0.7507 | 0.9957 | 0.9966 | **0.9967** |
| feature abs<0.005 均值 | 0.9224 | 0.9998 | 0.9998 | **0.9998** |
| exact>=99% 列 | 93 | 243 | 274 | **276** |
| abs<0.005>=99% 列 | 184 | 246 | 276 | **278** |
| 基础 OHLC/量额 | 0.9874 / 1.0 | 1.0 | 1.0 | **1.0**（仅 588490.SH 官方为空） |

- 构建输出：`temp/etf_final/6_ml_datasets/etf_factors/dt=20261218/data.parquet`
- 与当前代码一致（使用 `--refresh-panel` 重建 900 日面板缓存，缓存现含
  `W_raw_*` 原始 OHLC；旧缓存仍可通过除法回退精确还原 raw float32）。
- 多日抽检：20261222 重建验证覆盖 279/279、exact 0.9963 / close 0.9996、
  exact>=99% 274、close>=99% 278，残余 5 列见下文；`20261217`（保留当时已上市/
  历史标的、剔除次日才上市的 588490）此前验证为覆盖 277/279、exact 0.9968 /
  close 0.9998，新增两列当时未补全。
  `20261210` 之前不直比：当天官方快照与当前官方复权因子存在 4 个标的基础
  close 差异（盘后分红事件导致历史复权因子重算），属数据时点差异。

## 关键根因与修复（`tools/ashare_daily/ashare_daily/etf_factors.py`）

1. **官方复权因子**：`_default_adj_root` 优先读取官方
   `data/quantdb/3_financial_data/etf_adjust_factors`，基础 OHLC 与官方 1.0
   精确一致（唯一空值为官方缺复权因子的 `588490.SH`）。
2. **公式变量 float32-native 构造**（`_formula_engine_inputs`）：
   - 调整后 OHLC：`raw_f32 * adj_f32`，而不是 raw_f64 × adj_f64 后再转 float32；
   - `vwap = amount_f32 * 10000 / volume_f32 * adj_f32`（float32）；
   - `ret = c_f32 / dc_f32 - 1`（float32）；`dc`、`log_vol` 同样 native float32；
   - `ma*` / `adv*` 为 f32 面板上的 pandas rolling mean（输出 float32）；
   - `bench*_ret`、`tr`、`amp`、`log_amt` 等同步为 native float32。
3. **公式求值 dtype 语义**（`_ETFFactorEvaluator`）：
   - 变量为 float32；算术运算按 NumPy 原生 dtype 传播；
   - 数字字面量为强 float64 标量，数组与字面量运算提升为 float64；
   - `REF` / `DELAY` 保留输入 dtype；rank/rolling 等 helper 返回 float64；
   - `LOG/POWER/SQRT/SIGN/MAX2/MIN2/IF` 等逐元素 helper 不再强转 float64。
4. **直接特征修复**（`_direct_columns`）：
   - 动量 `mom_ret_*`/`mom_12_1` 改为有效观测序列 shift；
   - `vol_beta_300_60` 改为观测序列 `rolling cov / var`（min_periods=30）；
   - `cs_*` rank/z 在 target 股票池截面计算；`pos_up_ratio_20` 首日归零且满窗；
   - `vol_downside_20`、`LOW10`、`a158_VMA5/SUMP5`、`TDXGS_ATR20_RATIO`
     （`fmax` TR / `(c+1)`，min_periods=11）、`vol_atr_14`、`obv_slope_20` 等口径修正；
   - `JQ110_CCI_010/020` 使用 native float32 OHLC，按 float32 典型价 + 滚动中心
     + 满窗计算，两列 exact=1.0；
   - `feat_labs_bs` 分母常量由 `+1e-12` 修正为 `+1`。
5. **自建复权因子历史保留**（`ashare_daily/etf_adjust.py` + `build_reference_datasets.py`）：
   `build_etf_adjust_factors(..., official_root=...)` 通过
   `_preserve_official_history` 保留官方历史复权因子，仅追加官方最新日期之后的
   新日期；已按该逻辑同步修复 `data/ashare_build/reference/3_financial_data/etf_adjust_factors`。

## 第三轮新增修复（2026-12-27，247 → 277/279）

1. **公开字段字典隐藏 `+1` 口径扩展到 ETF 组合/研究特征**：QuantDB 公开字典中的
   `+1e-12` 常数还原为原公式 `+1` 后，22 列全部与官方逐值一致（exact=1.0）：
   `alpha_combo_03_20`、`feat_aagt_gt`、`feat_agpt_ag`、`feat_bin_std_diff`、
   `feat_cmlw_dw`、`feat_day_pt_lar`、`feat_dstd_hl`、`feat_mom_12_2`、
   `feat_regret_hcp`、`feat_srap_01`、`feat_ushr_us`、`feat_yunyue_cai`、
   `f13_0280`、`f13_0305`、`f13_0375`、`f13_0379`、`f13_0392`、`f13_0425`、
   `f13_0431`、`f13_0491`、`f13_0569`、`feat_day_pt_rur`。
2. **`feat_realised_skewness_20` / `feat_ret_skew_b3`**：完整口径为
   `MEAN(POWER((ret - MEAN(ret,20)) / (STD(ret,20) + 1), 3), 20)`（标差分位是
   `+1` 而不是省略或 `+1e-12`）。`feat_realised_skewness_20` exact 0.8665→**1.0**，
   maxdiff 6.06e-5→**1.4e-11**；`feat_ret_skew_b3` maxdiff 7.60e-6→**1.6e-12**。
3. **`gtja_190`**：完整公式分子/分母 SUMIF 的平方项不对称——分子条件分支用
   `(c/dc - 1 - (c/dc(19))^(1/20) - 1)^2`，分母条件分支用
   `(c/dc - 1 - ((c/dc(19))^(1/20) - 1))^2`；且 `POWER` 的底数在官方实现中按
   float64 计算（公式中显式 `* 1.0` 固定），exact=**1.0** / maxdiff 9.5e-7。
4. **`f13_0298`（MFI）**：完整公式为涨/跌资金流 `SUM(IF(..., typ*v, 0), 14)`，
   分母 `pos + neg + 1`，exact=**1.0**。
5. **`f13_0420`（RVI）**：完整公式为 `P / (P + N + 1)`，其中 `P`/`N` 为
   `ret > 0` / `ret < 0` 条件下的展开平方离差和，exact=**1.0**。
6. **`TDXGS_MAEMV_14_9`**：官方实现等价于 `MEAN(EMA_SPAN(h - l, 14), 9)`
   （并非含成交量的标准 EMV 公式），exact=**1.0**。
7. **`TDXGS_PDI_14_6` / `TDXGS_PDI_7_3` / `TDXGS_MDI_14_6` / `TDXGS_MDI_7_3`**：
   在 `factor_expr_np.py` 补齐 `pdi`/`mdi` 算子；`SMA(X,N,M)` 使用 `alpha=M/N`，
   真波幅组件用 `np.fmax` 忽略缺失值。两族参数 `6/14` 与 `3/7` alpha 相同，
   因此官方快照中 `*_14_6` 与 `*_7_3` 逐值相等；四列 exact=**1.0**。
8. **`factor_expr_np.py` 同时补齐 `maemv` 算子**（`MAEMV(h,l,v,N,M)`）并保留
   原有 `_CACHEABLE` 注册。

## 20261228 补全 `f13_0360` / `f13_0489`（已覆盖 279/279）

- 两列完整公式已补入 `etf_factors.py` 的 `_swing_formula()` /
  `ETF_EXTRA_FORMULAS`：
  `50*(c-dc+(dc-REF(o,1))+0.5*(c-o)) / (IF(AND(C>=A,C>=B), C+0.25*D, IF(A>=B, A+0.5*B+0.25*D, B+0.5*A+0.25*D)) + 1) * MAX2(A,B) / (MAX(h-l,20)+1)`，
  其中 `A=ABS(h-dc)`、`B=ABS(l-dc)`、`C=ABS(h-REF(l,1))`、`D=ABS(dc-REF(o,1))`；
  `f13_0360 = SUM(核心表达式,20)`。
- 落盘 float32 逐值验证：20261218 `f13_0360` n=1716、`f13_0489` n=1740，
  20261222 n=1734 / 1738，两日两列均 **exact=1.0、maxdiff=0、bit_equal=1.0、
  nan_mismatch=0**。
- 用当前代码重建 12-18、12-22 快照（无 `formula_errors`）：均 **279/279 覆盖**，
  未覆盖列 0。20261218：`feature_exact_mean=0.9967`、`feature_close5e3_mean=0.9998`、
  exact≥99% 276 列、abs<0.005≥99% 278 列；20261222：`0.9963 / 0.9996`、
  274 / 278 列。报告：`docs/etf_factors自建核对报告_20261222.md`、`temp/etf_report22.md`。

## 仍存在的残余

- 20261218 仅剩 3 个公式列残余 + 1 个边界列：`feat_wq_a045`
  （exact 0.1514 / abs<0.005 0.9430，max 0.4549）、`a101_082`（0.9713 / 0.9994）、
  `feat_wq_a029`（0.9758 / 1.0）、`pos_high_days_20`（exact=1.0，nan_mismatch 18）。
- 20261222 仅剩 5 个公式列残余：`feat_wq_a045`（0.1365 / 0.9003）、
  `a101_077`（0.8964 / 0.9994，max 0.1005）、`feat_wq_a029`（0.9678 / 1.0）、
  `a101_082`（0.9707 / 0.9994）、`a101_094`（0.9895 / 0.9982）；无单侧空值差异。
- `feat_wq_a045` 残差来自 `CORR(...,2)` 接近 ±1 的浮点尾差经嵌套 `R` 排序放大；
  `a101_082` / `feat_wq_a029` 等为嵌套 rank/corr 并列位次噪声；均未按单日或单票回填。

## 新会话接手须知

- 基准仍以官方 `data/quantdb/6_ml_datasets/etf_factors/dt=20261218/data.parquet`
  为准；截至最近检查 ModelScope 最新快照仍是 `dt=20261218`。不要拿未来日期
  或非官方快照当基准。
- 当前工作区存在其他会话大量未提交修改（`factor_dictionary.py`、
  `factor_expr_np.py`、`l2*`、docs、tests 等），本会话只改了
  `ashare_daily/etf_factors.py`、`ashare_daily/factor_expr_np.py`、
  `ashare_daily/etf_adjust.py`、`build_reference_datasets.py`、
  `validate_etf_factors.py`、校验报告、交接文档与临时校验脚本；不要
  `git checkout/stash/reset` 或覆盖其他会话文件。
- 本地缓存 `data/ashare_fin_cache/etf_panel/etf_panel_20261218_900.npz` 已用
  `--refresh-panel` 重建，新增 `W_raw_open/high/low/close` 原始 OHLC 字段；
  旧缓存没有 `W_raw_*` 时 `_formula_engine_inputs` 会回退用 adjusted/adj 还原。
- 自建 reference 复权因子目录已按官方历史同步（264 个有差异文件被修正），
  但验证/默认构建优先读取官方目录 `data/quantdb/3_financial_data/etf_adjust_factors`。
- 验证脚本口径：`exact = |diff| < 1e-5`，`close5e3 = |diff| < 5e-3`；
  基础列 `588490.SH` 因官方缺复权因子有 1 处空值差异，其余基础列全 1.0。
- 本轮验证现状（20261228 补全 f13_0360/f13_0489 后）：`279/279` 覆盖；
  20261218 `feature_exact_mean=0.9967`、`feature_close5e3_mean=0.9998`、
  `exact>=99%` 276 列、`abs<0.005>=99%` 278 列；20261222
  `0.9963 / 0.9996`、274 / 278 列。

## 关键文件速查

- 构建/公式口径：`tools/ashare_daily/ashare_daily/etf_factors.py`
  - `load_etf_panel` / `load_etf_variables`：面板与基础/直接特征输入
  - `_formula_engine_inputs`：官方 float32-native 公式变量
  - `_ETFFactorEvaluator`：官方 NumPy dtype 语义求值器
  - `_direct_columns`：非公式直接特征
  - `ETF_EXTRA_FORMULAS` / `FD_OVERRIDES`：公式补充/覆盖
- 公式算子：`tools/ashare_daily/ashare_daily/factor_expr_np.py`
  （本轮新增 `maemv` / `pdi` / `mdi`；`SMA` alpha=M/N；`np.fmax` 真波幅）
- 复权因子：`tools/ashare_daily/ashare_daily/etf_adjust.py`
  （`_preserve_official_history`），入口 `tools/ashare_daily/build_reference_datasets.py`
- 校验：`tools/ashare_daily/validate_etf_factors.py`
- 多日切片校验：`temp/etf_multiday_validate.py`（只读官方历史快照 + 本地 900 日面板切片）
- 最新结果：
  - `temp/etf_final/6_ml_datasets/etf_factors/dt=20261218/data.parquet`
  - `temp/etf_factors_validate.json`
  - `docs/etf_factors自建核对报告_20261222.md`

## 下一步建议

1. **`f13_0360` / `f13_0489`（已解决）**：完整公式已补入并验证
   20261218 / 20261222 两日 exact=1.0、maxdiff=0。
2. **`feat_wq_a045`**：`CORR(c,v,2)` 的 ±1 浮点尾差经嵌套 `R` 排序放大，当前
   exact 0.1514 / close 0.9430。已知与 factor_dictionary 的 `a045` 同类问题；
   可继续研究官方短窗相关系数内核/浮点顺序，但不要按股票或日期回填。
3. **`a101_082` / `feat_wq_a029`**：残差均为嵌套 rank/corr 并列位次（单日
   最大 0.0064 / 0.0012，abs<0.005 已 ≥0.9994），非整列公式错误；新日期
   `a101_077` / `a101_094` 优先排查面板/universe/浮点口径。
4. **多日回放注意**：`20261214~20261218` 基础 OHLC 与官方一致，可直接复算对比；
   `20261210` 及更早部分日期官方快照与当前官方复权因子有 4 个标的基础价差
   （历史分红导致复权因子重算），对比前先核对基础列。官方面板历史 universe
   应保留已退市/停牌但历史有值的列；未来才上市的标的在历史日需剔除（否则
   `IF(...,0)` 列会被零值污染）。
5. **若继续完善残余直接特征**：当前已覆盖列除上述 3 列外 exact 均 ≥99%；
   极少数边界行（`feat_wq_a015`、`a101_094`、`JQ110_AR`、`JQ110_BR` 等）
   仅为浮点并列位次误差，优先级低。

## 复现命令

```bash
PYTHONPATH="tools/ashare_daily;." .venv/Scripts/python.exe -m ashare_daily.etf_factors \
  --date 20261218 --out-root temp/etf_final --refresh-panel
.venv/Scripts/python.exe tools/ashare_daily/validate_etf_factors.py \
  --src temp/etf_final/6_ml_datasets/etf_factors/dt=20261218/data.parquet \
  --ref data/quantdb/6_ml_datasets/etf_factors/dt=20261218/data.parquet \
  --out-json temp/etf_factors_validate.json \
  --out-md docs/etf_factors自建核对报告_20261222.md
# 多日切片抽查（示例）
.venv/Scripts/python.exe temp/etf_multiday_validate.py 20261217
```

未执行 git push 或远程部署。

## 20261228 新官方快照探查（未改 `etf_factors.py`）

- 新官方 `etf_factors dt=20261221~20261225` 已落盘。已构建 `data/ashare_fin_cache/etf_panel/etf_panel_20261222_900.npz`，并用当前代码临时构建 `temp/etf_check22/6_ml_datasets/etf_factors/dt=20261222/data.parquet` 与官方 22 日快照对照，结果见 `temp/etf_validate22.json`、`temp/etf_report22.md`。
- 22 日对照（20261228 补全 f13_0360/f13_0489 后重建）：1,748 行、symbol 集合完全一致；6 个基础 OHLC/量额列 exact 全为 1.0；已覆盖特征 **279/279**；`feature_exact_mean=0.9963`、`feature_close5e3_mean=0.9996`、`exact>=99%` 274 列、`abs<0.005>=99%` 278 列。
- 除 18 日已知 3 列残余外，新日期还暴露：
  - `a101_077` exact=0.8964 / close=0.9994 / max=0.1005（18 日曾为 exact 0.9965 / max 0.000585）；
  - `a101_094` exact=0.9895 / close=0.9982 / max=0.1385（18 日 exact 0.9977 / max 0.214）；
  - 原有残余仍存在：`feat_wq_a045` exact=0.1365 / close=0.9003 / max=0.4592，`a101_082` exact=0.9707 / close=0.9994 / max=0.00891，`feat_wq_a029` exact=0.9678 / max=0.000863；
  - `feat_wq_a015` exact=0.9983 / max=0.00171，`JQ110_AR/BR/CCI_020` 在 0.996~0.9988。
  - 直接特征在新日期出现少量单侧空值差异：`pos_dist_high_250` / `pos_dist_low_250` 各 10、`vol_atr_14` 4、`amt_skew_20` 10 等，建议与面板历史/停牌口径一并核对。
- 本轮只读探查，未修改 `etf_factors.py` 或相关公式。按用户指示先记录发现，后续若继续优化优先检查新日期 `a101_077`/`a101_094` 是否与 ETF 历史 universe、面板/复权因子或 float32 运算口径有关，再处理 3 个核心残余列。
