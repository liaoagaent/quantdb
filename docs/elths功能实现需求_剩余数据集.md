# elths 功能扩展需求：补全 A 股剩余 15 个数据集

> 目标仓库：`D:\gitProject\elths`（`elths` Python SDK）
> 需求方：QuantMind `tools/ashare_daily`
> 日期：2026-12-22
> 范围：26 个 QuantDB 数据集中已完成 11 个日更外，**剩余 15 个数据集**所需的数据获取能力，全部从同花顺（THS）体系获取。
> 权威 schema：`config/features/ashare_legacy_dataset_schemas.json`（本仓库内，含 15 个数据集列名/dtype/样例行数）

---

## 0. 背景与现状

### 0.1 已完成、不在本需求内（11 个）

`daily_unadjusted`、`daily_forward`、`daily_backward`、`index_daily`、`margin_trading`、`valuation`、`technical_indicators`、`market_sentiment`、`features_daily`、`l1_factors`、`l1_l2_factors`。

### 0.2 本需求覆盖（15 个）

- 低频基础/财务（13 个）：
  `instrument_detail`、`sector_concept`、`index_weights`、`trading_calendar`、`balance`、`income`、`cashflow`、`capital`、`pershare_index`、`per_share`、`dividend_factors`、`holder_num`、`etf_adjust_factors`
- 因子计算表（2 个，最后做）：
  `factor_dictionary`、`etf_factors`

### 0.3 本机 THS 环境（实测）

- THS 安装目录：`D:\softwore\THS\同花顺`
- 本地数据下载中心缓存目录（截图中的「财务数据/股东户数/股本结构/净资产收益率/营业总收入」）：
  `D:\softwore\THS\同花顺\mx_722633390\download\Fin\hzp\`
  （当前该目录为空；需客户端 GUI 下载完成后才会落盘）
- THS 本地板块/行业文件：
  - `D:\softwore\THS\同花顺\stockspirit.ini`（名称→6 位代码）
  - `D:\softwore\THS\同花顺\industry.ini`（行业代码→成分股）
  - `D:\softwore\THS\同花顺\system\同花顺方案\ConceptRelation.json`（概念层级关系）
  - `D:\softwore\THS\同花顺\BlockUpdate\block_*.ini`（板块成分）
- elths 现有能力（可复用）：
  - `ThsClient.l2.history_depth10/history_ticks/history_orders/history_cancels/history_order_queue`
  - `ThsClient.bars.get(..., period=...)`，支持 `PERIOD_EX_DIV` 除权事件
  - `ThsClient.blocks.local_boards/local_constituents`、`list_dynamic_plates/query_dynamic_plate`
  - `ThsClient.auctions` / `minutes` / `quotes` / `trades` / `dxjl`
- elths **当前没有**：财务报表、财务指标、股东研究、分红、公司资料、指数权重、交易日历、ETF 专项接口；也**没有**触发 THS 客户端「数据下载中心」的 API（该功能目前无公开命令行入口）。

### 0.4 总体实现策略（elths 侧）

1. 优先实现 **THS 官方网页/F10 数据适配层**（HTTP/JSON/HTML 解析，返回规范化 DataFrame，可批量、可增量、无需 GUI）。
2. 同时提供 **本地下载缓存解析器**（解析 `download\Fin\hzp`、`finance/` 下客户端下载包）；若缓存加密/格式不可读，必须明确报错并记录格式探测结论，F10 仍可用。
3. `sector_concept` 用现有 `blocks` 本地文件增强实现；`trading_calendar` 用 THS 指数日 K 推导；`index_weights` 若 THS 页面无权重则返回明确 `NotAvailable`，由上层决定是否用 Tushare/官方指数文件兜底。
4. 所有接口输出必须可直接落 QuantDB parquet：后缀式代码（`000001.SZ`/`600519.SH`/`920xxx.BJ`）、日期字符串 `YYYYMMDD`、列名/dtype 对齐 schema JSON；不依赖 QuantMind 内部代码。
5. 不要打印/提交任何 token、Cookie、账号凭证；缓存文件写入 `D:\gitProject\elths` 的缓存目录或调用方指定目录。

---

## 1. 需要新增的 elths 公共能力

建议新增模块：

- `elths/finance.py` 或 `elths/f10/`：THS F10 财务/资料/股东/分红适配
- `elths/local_cache.py`：THS 客户端数据下载中心缓存解析
- `elths/market_data.py`（或扩展现有 `bars`）：交易日历、ETF K 线/复权
- 在 `ThsClient` 上挂载：`client.finance`、`client.f10`、`client.local_cache`（或独立函数，但需文档化）

公共约定：

- 所有函数接受 `code` 为 6 位代码、带后缀代码或 `ThsClient` 支持的代码；输出统一后缀式。
- 所有历史接口支持 `start_date: str | None`、`end_date: str | None`（`YYYYMMDD` 或 `YYYY-MM-DD`），默认返回全部可用历史。
- 返回 `pandas.DataFrame`（需安装/声明 pandas 依赖；若 elths 不想依赖 pandas，可返回 `list[dict]`，但需同步提供 `to_dataframe()`；推荐直接 DataFrame）。
- 失败策略：单股失败抛出明确异常并带 `code/字段/URL/状态码`；批量接口支持 `raise_on_error=False` 返回 `(df, errors)`。
- 并发：支持 `workers` 参数（默认 4~8），带限速/重试/退避；复用 THS 登录 Cookie/会话，避免每只股票重新登录。
- 缓存：按 `(接口, code, 日期范围, 版本)` 落盘缓存，支持 `refresh=False` 增量；缓存目录可配置（默认 `~/.cache/elths/` 或 THS 用户目录）。
- 解析容错：THS 页面字段名/单位/百分号/万元/亿元需统一为官方 schema 口径（见第 2 节）。

---

## 2. 接口清单与输出 schema

**所有输出列名、顺序、dtype 以 `config/features/ashare_legacy_dataset_schemas.json` 为准**；下列为函数与关键要求。

### 2.1 财务报表（`balance` / `income` / `cashflow`）

```python
def financial_statement(
    code: str,
    statement: Literal["balance", "income", "cashflow"],
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    raw: bool = False,
) -> pd.DataFrame: ...
```

- 输出列：
  - `balance`：75 列，前两列 `m_timetag`（报告期 `YYYYMMDD`）、`m_anntime`（公告日 `YYYYMMDD`），`Symbol`，其余 72 个财务字段（见 schema JSON：`cash_equivalents`、`tot_assets`、`tot_liab`、…）
  - `income`：18 列（`revenue`、`oper_profit`、`net_profit_excl_min_int_inc`、`revenue_q`、`s_fa_eps_basic_q` 等）
  - `cashflow`：68 列（`net_cash_flows_oper_act`、`net_cash_flows_inv_act`、`net_cash_flows_fnc_act` 等）
- 数值单位：元（与官方一致）；缺省值按官方口径 `0.0`（不要留空串/None）；缺失字段用 `np.nan` 或 `0.0` 需与 QuantMind 约定保持一致（默认对齐官方：可空字段按官方文件值）。
- 数据源优先级：
  1. 本地下载缓存 `download\Fin\hzp`（解析成功且覆盖所需日期时）；
  2. THS F10 财务页面/接口（主兜底，按股可获取全历史）；
  3. 其它 THS 财务接口（如有）。
- 关键：必须包含 `m_timetag` 和 `m_anntime`；不要按报告期覆盖同一 period 的多条更正公告，需保留官方同口径去重后的最新记录（与 QuantMind 写入策略一致）。
- 验收样本（`000001.SZ`）：`balance` 43 行（20160331~20260930），最新 `m_timetag=20260930`、`m_anntime=20261024`、`tot_assets=5952353861632.0`；`income` 43 行、最新 `revenue=32483000320.0`；`cashflow` 43 行、最新 `net_cash_flows_oper_act=283221000192.0`。

### 2.2 财务指标（`pershare_index` / `per_share`）

```python
def financial_indicators(
    code: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    raw: bool = False,
) -> dict[str, pd.DataFrame]: ...
```

- 返回 `{"pershare_index": df, "per_share": df}`（也允许分别提供 `pershare_index(code)` / `per_share(code)`）。
- `pershare_index`：79 列（`s_fa_ocfps`、`s_fa_bps`、`s_fa_eps_basic`、`net_roe`、`gross_margin`、`ebitda`、`equity_multiplier`、…）
- `per_share`：10 列（`net_profit_ttm`、`revenue_ttm`、`operating_cf_ttm`、`net_profit_parent_ttm`、`deducted_net_profit_ttm`、`net_cash_flow_ttm`、`investing_cf_ttm`）
- 单位：官方口径（ROE/毛利率等为百分数数值，如 `net_roe=7.04` 表示 7.04%，不要转成 0.0704）。
- 验收样本：`000001.SZ` 各 43 行，最新 `net_roe=7.04`、`s_fa_eps_basic=1.94`、`net_profit_ttm=43479998464.0`、`revenue_ttm=133874000000.0`。

### 2.3 股本结构（`capital`）

```python
def capital_structure(
    code: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame: ...
```

- 输出 9 列：`m_timetag, m_anntime, total_capital, circulating_capital, restrict_circulating_capital, Symbol, circulating_b_shares, circulating_h_shares, free_float_shares`
- 股数单位：股；整数（`Int64`/int64）。`m_timetag` 可为历史股本变动日期或报告期，`m_anntime` 为公告日。
- 数据源：本地「股本结构」缓存 / THS F10 股本结构页面；与 `corporation.capital_changes`（如 eltdx 只作参考）对齐。
- 验收样本：`000001.SZ` 51 行，最新 `m_timetag=20260930`、`total_capital=19405918208`、`circulating_capital=19405684736`、`free_float_shares=8160565760`。

### 2.4 股东研究（`holder_num`）

```python
def holder_research(
    code: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame: ...
```

- 输出 36 列，必须包含：`Symbol,m_timetag,m_anntime,holder_num,top1_holder_shares,top10_float_holder_shares,top10_holder_shares,institution_count,institution_holdings,qfii_institution_count,qfii_holdings,broker_institution_count,broker_holdings,insurance_institution_count,insurance_holdings,fund_institution_count,fund_holdings,social_security_count,social_security_holdings,private_equity_count,private_equity_holdings,finance_company_count,finance_company_holdings,annuity_count,annuity_holdings,top10_float_holder_a_shares,top1_float_holder_shares,bank_institution_count,bank_holdings,general_legal_person_count,general_legal_person_holdings,trust_institution_count,trust_holdings,special_legal_person_count,special_legal_person_holdings,national_team_holdings`
- 说明：客户端下载中心的「股东户数」包只覆盖 `holder_num`；其余十大股东/机构持仓细分需走 THS F10 股东研究页面/接口。
- 验收样本：`000001.SZ` 43 行，最新 `m_timetag=20260930`、`m_anntime=20261024`、`holder_num=406492`、`institution_count=141`、`institution_holdings=13165752320`、`fund_institution_count=132`、`fund_holdings=303378464`。

### 2.5 分红送配（`dividend_factors`）

```python
def dividend_history(
    code: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame: ...
```

- 输出 8 列：`time`（除权除息日，datetime64 或 `YYYY-MM-DD`）、`type`（字符串，官方样例 `'1'`/`'0'`）、`interest`（每 10 股现金分红，元）、`allotPrice`（配股价）、`stockBonus`（每股送转）、`allotment`（每股配股）、`Symbol`、`adj_factor`（累计复权因子）
- 同时实现除权事件接口（利用现有 bars）：
```python
def ex_dividend_factors(
    code: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame: ...  # 同上 schema，用于股票复权/ETF 复权
```
- 数据源：THS F10 分红融资页面 + `elths.bars` 的 `PERIOD_EX_DIV` 除权昨收/事件；两者对齐得到 `interest/stockBonus/allotPrice/allotment/adj_factor`。
- 验收样本：`000001.SZ` 33 行，最新 `2026-09-24`、`interest=2.49`、`adj_factor≈1.6501813549`。

### 2.6 公司资料/个股详情（`instrument_detail`）

```python
def instrument_detail(
    code: str | None = None,
    *,
    refresh: bool = False,
) -> pd.DataFrame: ...
```

- 目标 schema：63 列，见 schema JSON（`Symbol,Name,HqDate,HSStockKind,J_zgb,BelongHS300,BelongHSGT,BelongRZRQ,BelongHSKQZ,IsSTGP,IsQuitGP,IsHKGP,rs_hycode_sim,rs_hyname,blockzscode,tdx_dycode,tdx_dyname,MainBusiness,J_start,Zsz,Ltsz,FreeLtgb,IPO_Price,ZTPrice,DTPrice,fHSL,fLianB,ZAF,BetaValue,DynaPE,StaticPE_TTM,DYRatio,PB_MRQ,EverZTCount,YearZTDay,Unit,MinPrice,XsFlag,VolBase,DelayMin,QHVolBaseRate,HKVolBaseRate,IsQH,IsQQ,IsT0Fund,IsZCZGP,IsKzz,Kzz_HSCode,underly_setcode,underly_code,ActiveCapital,emp_num,RecentGGJYDate,RecentHGDate,RecentIncentDate,NoticeDate_Recent,RecentReleaseDate,RecentDZDate,ReportDate,ZTDate_Recent,DTDate_Recent,TopDate_Recent,StopJYDate_Recent`）
- 责任切分：
  - elths 负责：THS 代码表/公司资料/行业归属/本地板块（静态字段）+ 行情快照/日线能提供的动态字段；
  - QuantMind 负责：用本地日线、股本、涨停历史派生 `ZTPrice/DTPrice/fHSL/fLianB/DynaPE/StaticPE_TTM/EverZTCount/YearZTDay` 等，不要求 elths 全算；
- 最低要求：能提供全部股票 `Symbol/Name/industry/上市日期/总股本/流通股本/自由流通股本/所属板块` 等基础字段，以及 `ST/沪深300/沪深港通/两融/科创/创业板` 标记。

### 2.7 板块概念（`sector_concept`）

```python
def local_sector_members(
    ths_dir: str | None = None,
    *,
    boards: list[str] | None = None,
) -> pd.DataFrame: ...
```

- 输出 4 列：`SectorCode, SectorName, SectorType, Symbol`
- **重要修复**：现有 `local_boards()` 直接读 `stockspirit.ini` 会把约 5,000 只股票也当成板块（实测返回 5,632 条）；必须按板块目录/分类来源过滤，只保留真正板块，并识别 `SectorType`：
  - 概念板块（官方 68,954 行）
  - 地区板块（5,587 行）
  - 行业板块(一级)（1,435 行）
  - 行业板块(二级)（4,152 行）
  - 风格板块（6 行）
- 官方基准：`sector_concept/sector_members.parquet` 共 **80,134 行 / 579 个板块**；`SectorCode` 带后缀（如 `881101.SH`），`Symbol` 后缀式；样本 `881479.SH 电子化学品` 包含 `920526.BJ`；`881101` 种植业与林业 26 只。
- 数据来源：`industry.ini`、`system/同花顺方案/ConceptRelation.json`、`BlockUpdate/block_*.ini`、`stockspirit.ini` 等本地文件；返回前按官方类型/代码后缀标准化。
- 验收要求：板块数/成分股与官方基准重叠率尽量对齐；至少覆盖 5 类 SectorType；样本板块 `881101` 26 只与现有 `elths.blocks.local_constituents(name/881101)` 一致。

### 2.8 指数权重（`index_weights`）

```python
def index_weights(
    index_code: str | None = None,
    *,
    trade_date: str | None = None,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame: ...
```

- 输出 3 列：`Symbol, Weight, IndexCode`
- 需覆盖 7 个指数：`000016.SH`、`000300.SH`、`000688.SH`、`000852.SH`、`000905.SH`、`000906.SH`、`399006.SZ`
- 官方基准文件行数：000016=50, 000300=300, 000688=?, 000852=?, 000905=?, 000906=?, 399006=?（见 schema JSON `rows_per_file`）。
- 数据来源：优先 THS 指数 F10/成分权重接口；**如实测 THS 无权重表，接口可返回空 DataFrame/抛出 NotAvailable，但文档中必须写明结论，便于上层用中证/交易所官方文件兜底**。
- 验收样本：`000300.SH` 最新权重含 `600519.SH` 等 300 只，权重为百分数（如 3.912 表示 3.912%）。

### 2.9 交易日历（`trading_calendar`）

```python
def trading_calendar(
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame: ...
```

- 输出 2 列：`TradingDate`（`YYYYMMDD` str）、`IsTradingDay`（int，全部为 1）
- 官方基准：`20160104`~`20261231`，共 **2,672 行**（仅交易日，无周末/节假日行）
- 实现方式：从 THS 指数日 K（`000001` 上证指数/`000300`）提取全部有交易日期；或读取 THS 客户端本地日历；每年年初需覆盖到年末（可预生成）。
- 验收：时间范围/行数与基准一致；新增年份自动包含。

### 2.10 ETF 复权因子（`etf_adjust_factors`）与 ETF 行情（最后阶段）

```python
def etf_adjust_factors(
    code: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
) -> pd.DataFrame: ...
def etf_bars(
    code: str,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    adjust: Literal["none", "qfq", "hfq"] = "none",
) -> pd.DataFrame: ...
```

- `etf_adjust_factors` 输出同 `dividend_factors` 8 列：`time,type,interest,allotPrice,stockBonus,allotment,Symbol,adj_factor`；数据源为 THS ETF K 线 `PERIOD_EX_DIV` + 基金分红拆分接口/THS F10 基金资料。
- 官方基准样本 `158000.SZ` 77 行，最新 `time=2026-12-18`、`type='0'`、`adj_factor=1.0`。
- `etf_bars` 输出日线（`date/open/high/low/close/volume/amount`，复权可选），供后续 `etf_factors` 计算；`etf_factors`（288 列）由 QuantMind/因子引擎实现，不要求 elths 直接产出 288 列。

### 2.11 因子计算表（`factor_dictionary` / `etf_factors`）

- 这两张表不是 THS 下载接口的原始数据，而是因子计算产物：
  - `factor_dictionary`：571 列（核心 L1/L2 + 外部 Alpha；schema 见 JSON）；
  - `etf_factors`：288 列（ETF 量价/技术/外部 Alpha；schema 见 JSON）。
- elths 职责边界：只需提供底层原料（个股/ETF 日线、复权、财务/板块/概念、交易日历等）；因子计算器在 QuantMind `tools/ashare_daily` 实现，不要求塞进 elths。

### 2.12 THS 客户端数据下载缓存解析器（可选加速，但建议做）

```python
def parse_ths_download_cache(
    ths_dir: str | None = None,
    *,
    kinds: list[str] | None = None,  # finance, holder, capital, roe, revenue, etf_finance
    start_date: str | None = None,
    end_date: str | None = None,
) -> dict[str, pd.DataFrame]: ...
```

- 路径：`<ths_dir>/mx_722633390/download/Fin/hzp/...`、`<ths_dir>/finance/...`
- 截图确认的数据包：财务数据、可转债补充、净资产收益率、股东户数、股本结构、A股营业总收入_sz/sh、REITs基金财务数据；用户可自行在客户端选 6 个月下载。
- 当前目录为空，需下载完成后探测文件头/解包格式；若客户端缓存加密或不可读，请输出 `UnsupportedCacheFormatError` 并在 README 记录结论，不影响 F10 接口可用性。

---

## 3. 验收清单（elths 单元测试必须覆盖）

| 数据集/接口 | 最低验收断言 |
|---|---|
| `financial_statement("000001.SZ","balance")` | ≥43 行；75 列；最新 `m_timetag=20260930`、`tot_assets=5952353861632.0` |
| `financial_statement("000001.SZ","income")` | ≥43 行；18 列；最新 `revenue=32483000320.0` |
| `financial_statement("000001.SZ","cashflow")` | ≥43 行；68 列；最新 `net_cash_flows_oper_act=283221000192.0` |
| `financial_indicators("000001.SZ")` | `pershare_index` 79 列/≥43 行；`per_share` 10 列/≥43 行；最新 `net_roe=7.04`、`net_profit_ttm=43479998464.0` |
| `capital_structure("000001.SZ")` | ≥51 行；9 列；最新 `total_capital=19405918208`、`free_float_shares=8160565760` |
| `holder_research("000001.SZ")` | ≥43 行；36 列；最新 `holder_num=406492`、`institution_count=141` |
| `dividend_history("000001.SZ")` | ≥33 行；8 列；最新日期 `2026-09-24`、`interest=2.49`、`adj_factor≈1.65018` |
| `etf_adjust_factors("158000.SZ")` | ≥77 行；8 列；最新 `2026-12-18`、`adj_factor=1.0` |
| `local_sector_members(ths_dir=...)` | 输出 4 列、无股票误入板块；目标 579 板块/80,134 行；`881101` 26 只；五类 `SectorType` 均有 |
| `index_weights("000300.SH")` | 300 行/3 列/权重单位百分数；7 个指数支持或明确 NotAvailable |
| `trading_calendar()` | `20160104`~`20261231` 共 2,672 行；`IsTradingDay` 全 1 |
| `instrument_detail("000001.SZ")` | 63 列；核心静态字段非空；动态字段可留空由 QuantMind 计算 |
| `etf_bars("510300.SH", adjust="hfq")` | 日线列完整；可算前后复权 |
| `parse_ths_download_cache` | 目录存在时解析或明确抛不支持异常；不崩溃 |

## 4. 交付物

- `elths/finance.py`（或 `elths/f10/*.py`）：第 2.1~2.6 节接口 + 类型/字段映射常量
- `elths/local_cache.py`：本地缓存解析（第 2.12 节）
- `elths/blocks.py` 或扩展 `api/blocks.py`：`local_sector_members` 五类板块过滤/导出
- `elths/market_data.py` 或 `api/bars.py` 扩展：`trading_calendar`、`etf_bars`、`etf_adjust_factors`
- 单元测试：`tests/test_finance_f10.py`、`tests/test_sector_calendar.py` 等，使用 `000001.SZ`/`600519.SH`/`881101`/`510300.SH` 样本
- 示例 CLI（可选但建议）：`python -m elths finance --code 000001 --kind balance --out balance.parquet`，便于 QuantMind 命令行调用
- README/文档：更新 `D:\gitProject\elths` 文档说明新增 API、字段映射、缓存格式探测结论与限速策略

## 5. 优先级（建议实现顺序）

1. `local_sector_members`（sector_concept，最快见效；修掉股票混入板块问题）
2. `trading_calendar`（指数日线提取）
3. `financial_statement` / `financial_indicators`（财务 5 表，F10 优先+缓存解析）
4. `holder_research`、`capital_structure`、`dividend_history`
5. `instrument_detail`、`index_weights`
6. `parse_ths_download_cache`（等本地包落盘后）
7. `etf_bars` / `etf_adjust_factors`（ETF 最后做）
