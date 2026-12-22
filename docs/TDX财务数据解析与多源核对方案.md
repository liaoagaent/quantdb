# TDX 专业财务解析与多源财务数据核对方案

> 日期：2026-12-22
> 范围：QuantDB `3_financial_data` 下 7 张财务表 + `dividend_factors`
> 代码：`tools/ashare_daily/`
> 核对报告：见 `docs/多源财务数据核对报告_20261222.md`（由 `validate_fin_sources.py` 生成）
>
> **源选择结论（2026-12-22）**：THS/elths F10 财务数据核对后存在明显金额舍入、字段缺失与历史覆盖不足，**不作为财务主源**；7 张财务表以 **TDX gpcw** 为主源、`dividend_factors` 以 **TDX gbbq** 为主源。Tushare/东财仅用于公告日期、缺失股本事件补充与交叉核对；官方 QuantDB 历史保留为基线，每日增量按 key 合并写入。

## 1. 数据源与职责

| 来源 | 本地路径 | 用途 | 特点 |
|---|---|---|---|
| TDX 专业财务 | `D:\softwore\tdx\vipdoc\cw\gpcw*.zip` | `balance` / `income` / `cashflow` / `pershare_index` / `per_share` / `capital` / `holder_num` 主源 | Fn1~Fn658、覆盖 2016Q1~2026Q3 全市场 5,583 只 A 股；离线解析 |
| TDX gbbq | `D:\softwore\tdx\T0002\hq_cache\gbbq` | `dividend_factors` 主源 | category 1（除权除息）/15（送转）；按 gbbq 字段映射 |
| Tushare 本地 | `D:\tushare-data` | 财务三表/指标/股东户数/交易日历；公告日期 | VIP 快照目前仅 2026Q1~Q3；映射覆盖部分列；`trade_cal` 与官方 2,672 个交易日完全一致 |
| Tushare Pro API | `.env` 的 `TUSHARE_TOKEN` | 公告日期缓存（`balancesheet_vip` 43 期，仅取字段/日期） | 不依赖客户端；token 从不打印；也可作历史补数回退 |
| 东财 F10 / datacenter | 网络 API，缓存 `data/ashare_fin_cache/eastmoney/` | 财报/主要指标/股东户数/股本变动/分红/公司资料备用源与交叉校验 | F10 单次最多 5 个报告期，已自动分块；`ZYZBAjaxNew` 仅返回最近 9 期 |
| 官方 QuantDB 历史 | `data/quantdb/3_financial_data` | 基准（只读），用于对齐校验 | 不参与构造，只作为对比参考 |

TDX 桌面插件 `D:\softwore\tdx\PYPlugins\user\tqcenter.py` 的
`get_financial_data` 依赖运行中的客户端与 `GetProDataInStr` RPC；批量历史解析
直接读 `gpcw*.zip`（`eltdx.offline.history_financial`，与 `pytdx` 同格式），
Fn 字段口径与客户端专业财务数据一致。

## 2. 字段映射方法

- 配置：`config/features/ashare_tdx_fin_mapping.json`
  - 每个官方列对应 `{field: zero-based Fn index, fn: Fn序号, scale}`；
  - 以官方历史为基准、跨 6 个报告期随机 500+ 标的做全字段值匹配（容差
    `max(0.011, |y|*2e-5)`），要求 6 期一致；
  - 输出列顺序/数据类型以 `config/features/ashare_legacy_dataset_schemas.json` 为准。
- gpcw 的 `market_id` 全部为 0，不能作为市场判断；统一由 6 位代码前缀推导后缀：
  - `60/68` → `.SH`；`00/30` → `.SZ`；`4/8/92` → `.BJ`。
- 映射覆盖：

| 数据集 | 官方数值列 | TDX 直接映射 | 置零列 | 说明 |
|---|---:|---:|---:|---|
| balance | 72 | 67 | 5 | 5 个历史全零列（如 `receivable_related_party`） |
| income | 15 | 15 | 0 | TDX income 为单季度流量口径，与官方一致 |
| cashflow | 65 | 64 | 1 | `other_cash_effect` 历史全零 |
| pershare_index | 76 | 76 | 0 | 比率列官方按 2 位小数存，容差 `0.011` |
| per_share | 7 | 7 | 0 | 金额列按万元比例 `1e4` 还原 |
| capital | 6 | 6 | 0 | 仅报告期行；额外股本变动事件需与东财/其他源合并 |
| holder_num | 33 | 33 | 0 | 含股东户数、十大股东、机构持仓细分 |

- 已知小偏差（属源精度/更新差异，核对报告逐列列出）：
  - `pershare_index.s_fa_net_cfps`：约 1~3% 标的与官方两位小数口径差 0.01~0.07；
  - `per_share.investing_cf_ttm`：万元浮点精度导致少量标的差 ≤50 元；
  - `holder_num` 机构细分类少量标的与官方有 1 家/数千股差异。

## 3. 分红送配与复权因子

- `gbbq` category `1` / `15` → `dividend_factors` 行：
  - `interest=round(hongli_panqianliutong, 2)`；
  - `allotPrice=round(peigujia_qianzongguben, 2)`；
  - `stockBonus=round(songgu_qianzongguben, 2)`；
  - `allotment=round(peigu_houzongguben, 2)`；
  - `type=str(category)`，`time=datetime`。
- `adj_factor`：按 2016-01-01 起逐次除权事件累乘
  `prev_close / ((prev_close - 每10股派现/10 + 配股价/10*每10股配股/10) / (1 + 每10股送转/10 + 每10股配股/10))`；
  前收盘取官方 `daily_unadjusted` 前一交易日收盘价；事件发生前（或无前收盘数据时）保持 `NaN`。
- 与官方核对口径：`time/type/interest/allotPrice/stockBonus/allotment` 要求精确；
  `adj_factor` 允许 `1.5e-4` 绝对误差（由官方历史因子链路微小精度差导致，实测最大 <1e-4）。

## 4. 公告日期（`m_anntime`）

- 财务表所有 `m_anntime` 来自统一缓存 `data/ashare_fin_cache/announcements.parquet`；
- 生成脚本 `tools/ashare_daily/fetch_fin_announcements.py`：
  - 主路径：Tushare Pro `balancesheet_vip` 按报告期取 `ts_code,end_date,ann_date,f_ann_date`，
    选择原始 `ann_date`（与官方历史更一致），并合并本地 Tushare 公告；
  - 回退路径：`--provider eastmoney`（datacenter `RPT_DMSK_FN_INCOME` 按报告期批量）。
- 当前缓存覆盖官方 197,687 个 `(Symbol, 报告期)` 的 98.14%，覆盖部分与官方精确一致率 96.8%；
  未覆盖时构建器会回退为报告期并计数（`missing_announcement`），不会静默丢行。
- 东财/同花顺/新浪等后续补全只需覆写同格式缓存，无需改 TDX 构建器。

## 5. Tushare 本地数据适配

- 代码：`tools/ashare_daily/ashare_daily/tushare_fin.py`；
  - 映射配置：`config/features/ashare_tushare_fin_mapping.json`；
  - `income` 需先转单季度：仅对 `revenue/operate_profit/n_income_attr_p/basic_eps/total_revenue`
    做同财年减去上一季度累计值（`research_expenses/tot_compreh_inc/continuing_operations_net_profit`
    保持累计），与官方 TDX income 混合口径对齐；
  - 重复 `(ts_code,end_date)` 按 `update_flag/f_ann_date/ann_date` 保留最新一条；
  - `trade_cal`（SSE，`is_open=1`，20160104~20261231）共 2,672 行，与官方一致。
- 局限：本地 VIP 仅有 2026Q1~Q3 三个报告期，且 Tushare 财务科目覆盖官方列的子集
  （balance 28、income 8、cashflow 19、pershare_index 29 个有值列）；未映射列保持 NaN。

## 6. 东财 F10 / datacenter 适配

- 代码：`tools/ashare_daily/ashare_daily/eastmoney_fin.py`，映射配置
  `config/features/ashare_em_fin_mapping.json`：
  - 财报：`zcfzbAjaxNew`/`lrbAjaxNew`/`xjllbAjaxNew`，按 `companyType`
    自动识别（1=证券、2=保险、3=银行、4=一般企业），单次最多 5 个报告期，客户端自动分块；
  - `income` 仅对 `OPERATE_INCOME/OPERATE_PROFIT/PARENT_NETPROFIT/DEDUCT_PARENT_NETPROFIT/BASIC_EPS/TOTAL_OPERATE_INCOME`
    做单季度转换，`TOTAL_COMPRE_INCOME` 保持累计；
  - `ZYZBAjaxNew` 主要指标映射 `EPSJB/BPS/ROEJQ(→s_fa_weighted_roe)/ZCFZL/XSJLL/QYCS/KCFJCXSYJLR` 等 16 列，
    接口固定只返回最近 9 个报告期；
  - 股东户数 `RPT_F10_EH_HOLDERNUM`：只保留季末日期并去重；
  - 股本变动 `RPT_F10_EH_EQUITY`：提供 `merge_capital_sources(tdx_period_df, em_equity_df)`
    合并 TDX 报告期行 + 东财非报告期事件（TDX 优先）；
  - 分红 `RPT_SHAREBONUS_DET`（`PRETAX_BONUS_RMB` / `BONUS_IT_RATIO`）、公司资料 `RPT_F10_BASIC_ORGINFO`。
- 局限：东财 `ZYZBAjaxNew` 仅最近 9 期；`RPT_DMSK_FN_*` 批量公告每页 500 行、单期约 11 页较慢；
  东财股本变动事件的 `restrict_circulating_capital/free_float_shares` 与官方部分日期有差异，
  合并核对时仅作辅助源（官方基准核对结果见报告）。

## 7. 使用方式

```bash
# 1) 构建公告日期缓存（token 从环境/.env 读取，不打印）
python tools/ashare_daily/fetch_fin_announcements.py \
  --provider tushare_api --start 20160331 --end 20260930

# 2) 从本地 TDX 构建 7 张财务表 + 分红送配
python tools/ashare_daily/build_tdx_financial.py \
  --datasets balance,income,cashflow,pershare_index,per_share,capital,holder_num \
  --out-root data/ashare_build/tdx_fin \
  --announcements data/ashare_fin_cache/announcements.parquet
python tools/ashare_daily/build_tdx_financial.py --datasets dividend_factors \
  --out-root data/ashare_build/tdx_fin

# 3) 与官方历史逐列核对（输出 JSON + Markdown）
python tools/ashare_daily/validate_fin_sources.py --source tdx \
  --src-root data/ashare_build/tdx_fin --datasets all \
  --out-json temp/fin_validate_tdx.json \
  --out-md docs/多源财务数据核对报告_20261222.md

# 4) Tushare 本地 / 东财适配器核对
python tools/ashare_daily/validate_fin_sources.py --source tushare \
  --datasets balance,income,cashflow,pershare_index,holder_num \
  --out-json temp/fin_validate_tushare.json --out-md temp/fin_validate_tushare.md
python tools/ashare_daily/validate_fin_sources.py --source eastmoney \
  --symbols 000001.SZ,600519.SH,000002.SZ,300750.SZ,920000.BJ \
  --out-json temp/fin_validate_em.json --out-md temp/fin_validate_em.md
```

默认输出到独立构建目录 `data/ashare_build/tdx_fin`，不会覆盖官方
`data/quantdb`；确认核对通过后再用 `--write-quantdb` 或自行同步到正式目录。

## 8. 核对口径

- 行键：财务三表/指标/股本/股东户数 = `(Symbol, m_timetag)`；分红 = `(Symbol, time)`；
- 数值容差：`abs_diff <= max(0.011, |ref|*2e-5)`（百分比两位小数 + 大额浮点精度）；
  `adj_factor` 单独用 `max(1.5e-4, |ref|*1e-4)`；
- `match_ratio` = 双方均有值行中的匹配比例（保真度）；
  `coverage` = 源非空值 / 官方非空值；`recall` = 匹配数 / 官方非空值；
- 报告只把源有覆盖的列计入“列匹配”，未映射列单独列示为未覆盖列。
