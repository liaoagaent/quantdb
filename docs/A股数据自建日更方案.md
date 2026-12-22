# A 股数据自建日更方案（分阶段执行清单）

> 更新时间：2026-12-22
> 目标：A 股训练/推理所需的 **26 个数据集** 从官方周更切换为「官方历史 + 本地每日增量」。
> 官方数据集清单见 [量化数据集清单.md](量化数据集清单.md)；本地额外数据见 [本地额外数据说明.md](本地额外数据说明.md)。

## 0. 范围与基线

### 0.1 数据集范围（26 个）

- 行情（4）：`daily_forward`、`daily_backward`、`daily_unadjusted`、`index_daily`
- 基础板块（5）：`instrument_detail`、`sector_concept`、`index_weights`、`trading_calendar`、`margin_trading`
- 财务（9）：`balance`、`income`、`cashflow`、`capital`、`pershare_index`、`per_share`、`dividend_factors`、`holder_num`、`etf_adjust_factors`
- 技术衍生（3）：`valuation`、`technical_indicators`、`market_sentiment`
- ML 数据集（5）：`features_daily`、`l1_factors`、`l1_l2_factors`、`factor_dictionary`、`etf_factors`

> 另有本地额外数据（`min1_kline`、`min5_kline`、`index_industry`、`l2_snapshot`、`tdx_exday_daily` 等），已保留并标记，**不进入正式计算链路**；`tdx_exday_daily.py` 因依赖通达信客户端运行，已排除。

### 0.2 当前数据基线（2026-12-21 本地已与容器对齐）

- 容器 `/data/quantdb`（WSL `\\wsl$\Ubuntu-24.04\home\liao\quantmind-data\quantdb`）→ 本地 `data/quantdb` 已全量追平（46GB，52,348 文件）。
- 最新日期：`daily_*` / `index_daily` / `valuation` / `technical_indicators` / `market_sentiment` / ML 五件套 = **20261218**；`margin_trading` = **20261217**；本地 `daily_unadjusted` 还保留到 **20261221**。
- 官方历史因子口径固定，不重算历史；自建日更从官方截止日之后接续（缺口与切换日按影子验证结果确定）。

### 0.3 硬性约定

- 股票代码：QuantDB parquet / 湖内统一**后缀式**（`600036.SH`），Qlib 桥接层例外。
- 单位：`volume=股`、`amount=万元`（分钟线 amount=万元；核对时以现有官方分区为准）；L2 逐笔原始量需按手/零股换算为股。
- `l1_factors` / `l1_l2_factors` 的 OHLCV 沿用 `daily_backward`（后复权）口径；列名/dtype/schema 与现有官方分区完全一致（119 列 / 329 列）。
- 分区路径：`data/quantdb/<dataset>/dt=YYYYMMDD/data.parquet`（财务类按标的 `{symbol}.parquet`）。
- 写入：先写 `.tmp` 再 `os.replace` 原子替换；新分区写 provenance（source、formula_version、created_at、row_count、NaN ratio、sha256/manifest）。
- 官方历史分区只读不改；自建只写新日期；保留原始 L2 仅短期 staging（可重试/审计），不长期归档全量原始数据。
- `factor_dictionary` 为动态因子库文件，需确认是否逐日镜像（当前看每日分区均有 data.parquet）。

## 1. 数据源与计算分层

```text
盘后（Windows 采集节点，计划任务）
  ├─ A. 日线/分钟：本地通达信 vipdoc / eltdx（已有 tdx_min/day_to_quantdb）
  ├─ B. 复权因子/除权事件：eltdx corporate / elths / 本地事件表 → daily_forward/backward
  ├─ C. 财务/基础表/行业概念：elkdx/elths/官方低频同步 → valuation、features_daily 等
  ├─ D. L2 原始采集（eltdx + elths，盘后批量，逐股流式）：
  │     ├─ 3 秒十档：elths.history_depth10(任意历史日) / eltdx .img
  │     ├─ 当日逐笔成交：elths.history_ticks / eltdx L2Session.day
  │     ├─ 当日逐笔委托+撤单：elths.history_orders/history_cancels / eltdx orders
  │     ├─ 委托队列：elths.history_order_queue（视因子需要）
  │     └─ 集合竞价：elths/eltdx auctions.series + trades
  ├─ E. L1 因子引擎（复刻 119 列）→ 6_ml_datasets/l1_factors
  ├─ F. L2 因子引擎（211 列，5 个模块）→ 合并为 l1_l2_factors（329 列）
  ├─ G. 校验：与日线成交量/额、行业/市场截面、官方周更影子逐列对比
  └─ H. 下游刷新：Qlib cache / PG stock_daily_latest / DuckDB 视图重启

容器/后端（读取同一 data 卷）
  └─ 训练/推理/回测按现有路径读取
```

### 数据源能力与限制（P0 需实测确认）

- `elths`：缓存登录（`~/.ths_qr_credentials.json`，30 天）；`history_depth10(code, date)` 支持任意历史日的 3 秒十档；`history_ticks/orders/cancels/order_events/order_queue` **仅当日**；`trades.history` 可回补历史 3 秒成交；`auctions.series/close_series` 历史可用。
- `eltdx`：`L2Session.day(code)` 可盘后拉当日全量逐笔+委托（实测 002436 约 36 万成交+61 万委托约 6.5s，列式 36MB）；`HishfSession` 历史 `.tck/.img` 回放（保留范围待实测）；7709 提供 K 线/复权/财务/板块等。
- 凭证：`D:\l2capture`（eltdx L2 5 个 bin 文件，已存在）；`~/.ths_qr_credentials.json`（已存在，2026-12-21 更新）。
- 环境：`D:\gitProject\elths\.venv` 可导入 elths；`D:\gitProject\eltdx\.venv` 可导入 src 版本（含 l2）；QuantMind `.venv` 当前 eltdx 3.3.2 站点包不含 `l2` 模块，需统一依赖/环境方案。

## 2. 分阶段计划

### P0 摸底与口径固化（当前进行）

- [x] P0-1 数据源连通性 smoke（结果见 `docs/P0_数据源探测结果.md`）：
  - eltdx 7709 日线/复权/财务 API：可用（日线、复权因子实测成功）
  - eltdx L2 `l2.connect(credentials=D:\l2capture)` → snapshot/day 可用（day 单股约 1s）
  - elths `connect_cached()` 成功；`history_depth10` 任意历史日单股 ~0.5s（20261218/20261106 均成功）；当日 `history_ticks/orders/cancels` 可用
  - eltdx `HishfSession` 历史 `.tck/.img`（2020-12 起）20261106/20261218 单股实测可用（~0.4-1s/股）
- [x] P0-2 口径清单（已生成基线，84 列待补定义）：
  - L1 119 列：`config/features/ashare_l1_l2_factor_spec_v1.json` `l1_columns`
  - L2 211 列：127 列 V5 字典已有公式 + 84 列待推导；清单见 `config/features/ashare_l1_l2_factor_spec_v1.json` / `docs/A股因子口径清单.md`
  - 后续将该 JSON 扩展为可执行 `factor_spec`（补全公式/窗口/阈值/NaN 规则）
- [x] P0-3 影子对比可行性：确认官方历史/最近周更日期与自建可回溯原始数据有重叠日（2026-12-18 已用 Rust 采集 5 股样本与官方 `l1_l2_factors` 对齐；全市场重叠日对比进行中）；验收指标见 `docs/P4_影子运行与切换Runbook.md`
- [x] P0-4 确定采集运行位置与依赖：采集运行在 Windows 本机（Rust 采集器 + `D:\l2capture` 凭证；无需 TDX 客户端）；Linux 服务器复用已编译二进制/凭证方案见 `docs/P4_影子运行与切换Runbook.md`，eltdx/elths 仍使用各自环境
- 产出：探测结果报告 + 因子口径清单 + 验收阈值定义
- 验收：至少 1 只股票的 elths 十档历史与 eltdx/elths 当日逐笔能成功拉到并落盘；211 列口径清单无遗漏

### P1 L1 日更工厂（首版已落地，持续校准）

- [x] 复权事件表维护 + `daily_forward` / `daily_backward` 目标日增量（复权因子比例法；除权日全历史重写/事件表更新待补 P1b）
- [x] `valuation`、`technical_indicators`、`market_sentiment` 日更生成（校验通过，见 `docs/P1_L1数据日更进展.md`）
- [x] `features_daily`（78 列）日更生成
- [x] `l1_factors`（119 列）日更生成（结构/绝大多数列已对齐，部分列待校准）
- [x] `margin_trading` 已接入日更（`margin_update.py`，Eastmoney 两融接口；20261218 已生成 3,897 行）；基础板块四张快照表与财务九件套按低频快照维护（保留最新快照，不逐日重写）；`etf_factors` 288 列中仅基础行情因子可自建，外部 Alpha 列依赖上游因子库
- [~] `etf_factors` 日更：已确认结构与来源依赖（288 列 = 基础量价因子 + 大量上游 Alpha 特征），自建范围限可复刻的行情因子，完整列需上游因子库；已纳入低频/待接清单
- [x] 历史重叠日回算校验报告固化（`docs/P1_L1数据日更进展.md` 已有 12/18 首轮对照，`validate_daily.py` 可输出 JSON/Markdown）
- 验收：历史重叠日 L1 列覆盖/行数一致；数值列截面 Spearman ≥ 目标阈值（待 P0 定，建议 0.99）；单位/复权/NaN 口径一致

### P2 L2 原始采集与 staging（进行中）

- [x] Rust 采集器 `tools/ashare_collector`（eltdx hishf 通道，`.tck` 逐笔 + `.img` 3 秒十档，并发/重试/续跑）
- [x] 独立原始 staging 目录 `data/ashare_l2_raw/`（已建 `LOCAL_STAGING.md` 标记；不污染 `quantdb`，不进 26 数据集清单）
- [x] Python 封装/读取器 `tools/ashare_daily/`（`collect_l2.py` 自动从官方 `daily_forward` 取股票池；`l2_io.py` 读 `.bin.gz`）
- [x] 小样本验证：600519 tck 事件与 elths/eltdx 对账一致；000001 成交量/额与日线一致
- [x] elths 第二源/校验完成（`history_depth10` 任意历史日 ~0.5s/股；当日 `history_ticks/orders/cancels` 可用；`bars` 本机超时不影响主链路）
- [x] 全市场采集耗时/单日数据量实测：5,223 标的 / 12 并发 / 1,142s / 3.76GB；结果见 `docs/P2_全市场采集实测.md`
- [x] `.img` 时间戳对齐与口径结论（`[09:15,15:00]`、重复/跳变处理、手→股换算，见 `docs/P2_全市场采集实测.md`）
- [x] staging 保留/清理策略（`cleanup_staging.py --keep-days 7`）+ 每日调度/端到端入口（`run_daily.py`）
- 验收：单日全市场采集完成（或明确覆盖率阈值）；重复运行幂等；缺失股票可重试；staging 可清理

### P3 L2 因子引擎（首版已落地，持续校准）

- [x] 按 5 模块实现 211 列（完整 schema 已实现；84 列缺失定义用代理/推导公式，持续校准）：
  1. 盘口/价差/深度（~60 列）← 3 秒十档
  2. 成交/资金流/VPIN/波动/微观结构（~80 列）← 逐笔成交 + 竞价
  3. 委托/撤单（~25 列）← 逐笔委托/撤单/队列
  4. 时段/集合竞价/zone 因子（~20 列）← 竞价 + 分时段聚合
  5. 滚动派生（~10 列）← 20 日状态
- [x] 历史重叠日校准：2026-12-18 全市场 5,218 只影子对比完成；已从 `scripts/l2_alpha300_factors.zip` 定位并接入 211 列完整公式，联网核对公开定义并修复同毫秒稳定排序后，L2 211 列 match 138 / high 14 / medium 54 / low 5（Pearson 平均 0.9806，中位 1.0；L1 部分因输入官方 l1 全 match）；详见 `docs/L2公式联网核对.md`、`docs/P3_L2因子引擎进展.md` 与 `docs/P3_全市场影子对比_20261218.md`
- [x] 生成 329 列 `l1_l2_factors`（118 列 L1 去 `time` + 211 列 L2；2026-12-21 全市场 5,215 行已生成）
- [x] provenance/manifest/audit JSON（`provenance.json` / `run_manifest.json` / `audit`）；`factor_spec` 版本化（sha256 写入 provenance）
- 验收：行数/股票集与官方日一致；各列缺失率合理；截面 Spearman/分布偏差达标；单日全市场计算耗时可控

### P4 影子运行、切换与运维

- [ ] 每日影子生产（写入 staging/新日期分区，不覆盖官方）≥ 2 周，期间捕获官方周更做逐列对比报告
- [ ] 选定切换日 `T0`：官方截止日之前用官方；`T0+1` 起用自建；缺口日用历史可得原始数据回补（十档可任意日；逐笔委托/撤单仅当日/eltdx hishf 视实测）
- [ ] 下游刷新：`ensure_qlib_cache()`、PG `stock_daily_latest`、重启 `quantmind`/`celery-worker` 释放 DuckDB 视图缓存
- [ ] 训练/推理接入确认：训练前自动 QuantDB 同步改为不覆盖自建分区（`skip_data_sync`/仅同步非第 6 类）、模型元数据记录 `feature_version/factor_spec_version`
- [ ] 监控告警：每日分区存在性、行列数、NaN 比例、与上一日分布漂移、采集耗时/失败股数
- [ ] 回滚预案与 runbook（切换失败回退官方数据/模型）
- 验收：连续多日自动运行无人工干预；影子对比通过；训练/推理端到端跑通

## 3. 关键风险与待确认项

1. **逐笔历史不可回补**：elths 历史逐笔委托/撤单仅当日；漏跑需靠 eltdx `HishfSession` 历史 `.tck`（需实测保留范围）。因此每日盘后采集任务必须高可靠 + 当晚重试；越早开始采集越好。
2. **84 列 L2 因子无官方公式**：需推导定义并用官方周更做影子校准；若个别列无法稳定复刻，考虑剔除/重训策略。
3. **口径差异**：官方 L2 来源未知（可能为 Wind/CSMAR 3 秒快照+逐笔），与 elths/eltdx 数据在采样/方向推断/竞价覆盖上可能不同；以截面排序相关性为主验收。
4. **运行环境**：采集依赖 Windows 本机凭证与工具（`D:\l2capture`、`~/.ths_qr_credentials.json`、TDX vipdoc）；Linux 服务器部署需验证 elths 原生扩展与凭证可用性。
5. **数据量**：全市场原始 L2 每日可达数 GB~数十 GB；只保留短期 staging，长期只留派生 329 列因子。
6. **ETF 数据**：`etf_factors` 在清单内，但当前 `tdx_day_to_quantdb.py` 白名单只同步股票；ETF K 线来源（`4_bond_etf/etf_kline` 或 eltdx/elths）需在 P1/P2 确认。

## 4. 推荐执行顺序（尽快启动的最小闭环）

1. P0 探测（半天~1 天）
2. 先做 L1 日更 + 采集 staging（P1 + P2 前半，2~4 天）
3. 先做高确定性 L2 列（十档/成交/基础盘口）上线影子（P3 迭代，3~5 天）
4. 补齐委托/撤单/长尾列 + 影子对比 + 切换（P4，1~2 周）

当前状态：见 `docs/量化数据集清单.md`、`docs/本地额外数据说明.md`；P0 结果将补充到 `docs/P0_数据源探测结果.md`。
