# A 股 L1 / L1+L2 因子口径清单（P0 基线）

> 生成：2026-12-21，依据官方分区 `dt=20261218`，机器可读清单：`config/features/ashare_l1_l2_factor_spec_v1.json`。
> 更新：2026-12-22 —— L2 211 列公式已全部在项目归档包 `scripts/l2_alpha300_factors.zip` 中定位并移植到 `tools/ashare_daily/ashare_daily/l2_ref/`（127 列 V5 字典 + 84 列归档模块），下文第 3 节保留为历史缺失清单，**不再属于未补齐列**。

## 1. 规模与来源

- `l1_factors`：**119 列**（symbol/date/OHLCV + 因子 + `time`）。
- `l1_l2_factors`：**329 列** = L1 共有字段（不含 `time`，118 列）+ **L2 因子 211 列**。
- L2 211 列：`quantdb_factor_v5` 字典覆盖 127 列；其余 84 列已从 `scripts/l2_alpha300_factors.zip` 的 12 个模块定位并实现（全部 211 列均有定义；20261221 实测输出 211/211 列、无常量列）。

## 2. 按计算模块划分（L2 211 列）
- L2 其他/待归类: 14 列
- L2 盘口/价差/深度: 78 列
- L2 成交/资金流/波动: 99 列
- L2 委托/撤单: 20 列

## 3. 缺失公式的 L2 列（84 列）

- `micro_liquidity_amihud_5`
- `micro_liquidity_turnover_decay`
- `micro_liquidity_extreme`
- `micro_liquidity_roll`
- `micro_liquidity_cost`
- `micro_liquidity_twa`
- `micro_liquidity_relative_spread`
- `micro_liquidity_holden`
- `micro_vpin_100`
- `micro_vpin_kyle`
- `micro_vpin_quantile_ratio`
- `micro_vpin_tail_risk`
- `micro_vpin_entropy`
- `micro_adverse_selection`
- `micro_realized_spread`
- `micro_adverse_selection_cost`
- `micro_spread_decomposition`
- `micro_information_share`
- `micro_toxicity_persistence`
- `micro_vpin_hurst`
- `micro_vpin_conviction`
- `micro_informed_ratio`
- `micro_vpin_bayesian`
- `vol_turnover_total`
- `vol_price_divergence`
- `vol_large_trade_intensity`
- `vol_tick_density`
- `micro_qsp_time`
- `micro_esp_equal`
- `micro_esp_volume`
- `micro_spread_slope_1_5`
- `micro_spread_vol_ratio`
- `vol_realized_rv`
- `vol_realized_rrv`
- `vol_realized_rskew`
- `vol_realized_rkurt`
- `vol_realized_5min`
- `vol_realized_10min`
- `vol_realized_15min`
- `vol_realized_jump`
- `vol_realized_sjv`
- `flow_sell_ratio`
- `flow_imbalance_volume`
- `micro_vpin_ma_5`
- `micro_vpin_ma_20`
- `micro_vpin_delta_5`
- `micro_vpin_zscore_20`
- `micro_vpin_surge`
- `micro_vpin_trend`
- `micro_depth_bid`
- `micro_depth_ask`
- `micro_depth_ratio_10`
- `micro_depth_weighted_bid`
- `micro_depth_weighted_ask`
- `micro_depth_slope`
- `micro_depth_recovery`
- `micro_depth_extreme`
- `flow_cancel_rate`
- `flow_cancel_buy_rate`
- `flow_cancel_sell_rate`
- `flow_cancel_imbalance`
- `flow_cancel_depth_dist`
- `flow_cancel_hft_ratio`
- `flow_cancel_spoof`
- `flow_order_book_rebuild`
- `flow_cancel_price_deviation`
- `flow_cancel_post_price_change`
- `flow_order_type_diversity`
- `micro_open_gap`
- `micro_call_auction_vol_ratio`
- `micro_close_auction_impact`
- `micro_close_squeeze`
- `micro_zone_morning_evening_ratio`
- `micro_jump_count_1pct`
- `micro_jump_skew`
- `micro_jump_recovery_time`
- `micro_kyle_lambda`
- `micro_price_impact_large`
- `micro_impact_permanent_ratio`
- `micro_impact_decay_half_life`
- `micro_jump_flag`
- `micro_trade_interval_median`
- `micro_trade_buy_pressure`
- `micro_trade_sell_pressure`

## 4. 下一步（P0-2/P3）
- 对 127 列 V5 有定义列：核对公式细节（采样频率/窗口/阈值/NaN）并写成 `factor_spec` 可执行实现；
- 对 84 列缺失列：按历史官方数据与原始 L2 推导定义，并在重叠日期上用截面 Spearman/分布对比校准；
- L1 119 列：按 `l1_factors` 现有列逐列复刻（输入来自日线+复权+估值+财务+行业/概念），可用历史重算直接校验。
