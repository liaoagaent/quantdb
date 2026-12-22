# l2_ref — 官方 L2 因子公式参考实现

本目录的 12 个 `factor_2_*.py` 来自项目内归档包 `scripts/l2_alpha300_factors.zip`
（`l2_alpha300_package/`，QuantMind 内部 L2 高频因子计算脚本），覆盖：

| 文件 | 模块 | 说明 |
|---|---|---|
| `factor_2_1_spread.py` | 2.1 价差与微观结构 | 报价/有效价差、时间/量加权、盘口斜率、价差恢复、U 型 |
| `factor_2_2_rv.py` | 2.2 已实现波动率与跳跃 | 5/10/15 分钟 VWAP RV、RRV、偏度峰度、分时段 RV、跳跃/SJV |
| `factor_2_3_flow.py` | 2.3 资金流与不平衡 | 主动买卖额/量、四档单、分时段失衡、5 分钟自相关/回复、MFI |
| `factor_2_4_vpin.py` | 2.4 VPIN | 等量桶 VPIN 8/20/50、MA、delta、zscore、trend、surge |
| `factor_2_5_depth.py` | 2.5 订单簿深度 | 十档深度/比率/加权价/集中度/斜率/恢复/分时段/波动/失衡 |
| `factor_2_6_order_flow.py` | 2.6 委托与撤单 | 撤单率/买卖撤单率/不平衡、撤单价差/寿命/HFT/虚假单/重建 |
| `factor_2_7_segment.py` | 2.7 分时段特征 | T1-T8 成交量分布、分时段 RV/价差占比、竞价/午休/尾盘 |
| `factor_2_8_jump.py` | 2.8 跳跃与冲击 | 跳跃计数/大小/偏度/恢复/聚集、Amihud、Kyle λ、冲击成本/衰减 |
| `factor_2_9_sequence.py` | 2.9 成交序列 | 到达间隔、方向自相关/转移、连续长度、四状态熵、买卖压力 |
| `factor_2_10_liquidity.py` | 2.10 流动性 | 5/20 窗口 Amihud、流动性比率/成本/深度比/集中度/U 型/Roll |
| `factor_2_11_toxicity.py` | 2.11 信息不对称与毒性 | VPIN100/Kyle/分位/尾部/熵、逆向选择、已实现价差、信息份额、Hurst |
| `factor_2_12_volume.py` | 2.12 成交量结构 | 换手集中度、分钟量价相关/背离、大单强度、偏度峰度、基尼、持续性 |

## 与归档脚本的差异（仅为适配/性能/健壮性）

- `hf_common.py` 替换为内存上下文实现（`set_context(snap, deal, order)`），由
  `ashare_daily/l2.py` 将 Rust 采集的 `.tck/.img` 转成脚本期望的
  `snap/deal/order` 字段（Wind 兼容口径）；不再依赖 7z/CSV 文件。
- `factor_2_11_toxicity.py`：`micro_spread_decomposition` 对快照时间戳去重后 reindex，
  避免重复秒级快照触发 pandas duplicate-label 异常。
- `factor_2_6_order_flow.py`：`flow_cancel_post_price_change` 由逐笔 Python 循环改为
  `np.searchsorted` 向量化，结果等价且全市场提速。
- `factor_2_5_depth.py`：`micro_depth_slope` 计算 mask 排除价格为 0 的无效深档（原始
  TDX `.img` 偶发“有量无价” stale 档位；Wind 原数据无此异常），并向量化该列；
  `micro_depth_recovery` 同样向量化。
- **所有模块的 `sort_values('seconds')` 统一改为 `kind='mergesort'`**：TDX 逐笔同一毫秒存在
  多笔成交，默认 quicksort 会打乱同毫秒顺序，导致 VPIN/RV/跳跃/信息份额/冲击衰减等列偏差；
  稳定排序保留原始成交序列，全市场影子 L2 低相关列由 10 降至 5、match 由 84 升至 138。
- 公开公式核对记录见 `docs/L2公式联网核对.md`。

## 口径要点

- 委托/成交序列以 `scripts/l2_alpha300_factors.zip` 脚本为准；原始采集来自 eltdx
  `HisfSession` 的 `.tck/.img`，与官方 Wind 快照源在采样/异常档位上有细微差异。
- 金额类因子：官方 `l1_l2_factors` 中 `flow_*_net`/`flow_buy_amount`/`flow_sell_amount`
  以 **万元** 存储（脚本内部为元，后处理换算）。
- `.img` 十档量原始单位为手，适配层统一 ×100 转为股。
