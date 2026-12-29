# tools/ashare_daily

A 股数据自建日更的独立代码包（放在项目内，独立于官方 QuantDB 同步链路）。

## 目录

```
tools/ashare_daily/
  README.md
  collect_l2.py                 # 封装 Rust 采集器：构造股票池 + 调用 ashare-collector
  build_daily.py                # P1 L1 日更流水线（index/复权/技术/情绪/估值/features/l1）
  build_l2_daily.py             # L1 + 原始 L2(.tck/.img) -> l1_l2_factors（329 列）
  build_l2_wind.py              # L1 + Wind CSV 原始 L2 -> l1_l2_factors（高精度影子/日更）
  audit_l1_l2.py                # 内存重算并逐值核对，仅读取原始数据和对照分区
  build_l2_elths.py             # 快速增强：.img 行集 + elths 精确股数覆盖
  run_daily.py                  # 端到端日更入口（采集可选 + L1 + L2 + provenance/manifest）
  validate_daily.py             # 与官方重叠日逐列影子对比（JSON + Markdown）
  check_daily.py                # 监控/健康检查（分区存在、行数、NaN、原始覆盖）
  cleanup_staging.py            # staging 清理（默认 dry-run，--delete 才删）
  margin_update.py              # 两融余额日更（Eastmoney API）
  update_reference.py           # 低频/财务/外部因子 15 数据集自更新 CLI（本地优先，--online 刷新远端）
  build_tdx_financial.py        # 本地 TDX 专业财务 gpcw + gbbq -> 官方 7 财务表/分红因子
  fetch_fin_announcements.py    # 公告日期缓存（Tushare API / EastMoney）
  validate_fin_sources.py       # TDX / Tushare / EastMoney 对官方历史逐列核对
  validate_reference_sources.py # 基础快照/板块/指数权重/ETF复权因子 对官方核对
  validate_factor_dictionary.py # factor_dictionary 571 列快照按日期对官方核对
  validate_factor_dictionary_multiday.py # factor_dictionary 多日快照一致性校验（默认 20261215~18）
  validate_etf_factors.py     # etf_factors 288 列快照对官方 20261218 核对
  build_reference_datasets.py   # 基础快照/板块/指数权重/ETF复权因子/因子字典/ETF因子 CLI
  ashare_daily/
    __init__.py
    common.py                   # 路径/分区读写/原子写/股票池
    l2_io.py                    # Rust 列式二进制 .bin.gz 的读取/校验/summary
    index_update.py             # index_daily 用 eltdx 7709 补齐
    derive.py                   # 复权/技术指标/市场情绪/估值/features_daily
    l1.py                       # L1 因子引擎（119 列）
    l2.py                       # L2 因子引擎（211 列，适配 .tck/.img -> Wind 口径）
    wind_io.py                  # Wind/baidudesk 行情/逐笔成交/逐笔委托 CSV 读取与快照补齐
    fin_schema.py               # 官方 15 数据集 schema/代码后缀/映射配置加载
    reference_update.py         # 低频/财务/ETF/外部因子自更新核心（增量按 key 合并，保留官方历史）
    tdx_fin.py                  # gpcw*.zip 专业财务（Fn1..658）-> 官方 7 财务表
    tdx_dividend.py             # gbbq category 1/15 -> dividend_factors + 复权因子
    tushare_fin.py              # D:\tushare-data 本地 VIP 表/交易日历/公告日期适配
    eastmoney_fin.py            # EastMoney F10 财报/指标/股东/股本/分红/公司资料适配
    fin_compare.py              # 多源与官方历史逐列对齐核对/报告
    eastmoney_fund.py           # EastMoney F10 ETF 分红/拆分事件抓取与缓存
    etf_adjust.py               # ETF 复权因子构建（TDX gbbq + EastMoney 分红）
    tdx_local.py                # TDX 本地行业/地区/概念板块解析
    tushare_api.py              # Tushare Pro API（带磁盘缓存，token 读环境/.env）
    instrument_detail.py        # 基础快照 instrument_detail 多源构建
    sector_concept.py           # 板块成分 sector_concept 构建
    index_weights.py            # 指数权重 index_weights 构建
    factor_expr.py              # V5 因子公式解析器/reference pandas 求值器
    factor_expr_np.py           # NumPy 矩阵因子求值器（多进程加速）
    factor_dictionary.py        # factor_dictionary 571 列快照构建（V5 公式）
    etf_factors.py              # etf_factors 288 列快照构建（复权 ETF 面板 + 公式）
    l2_ref/                     # 从 scripts/l2_alpha300_factors.zip 归档的 12 个 L2 公式模块
  tests/
    test_l2_io.py
    test_wind_io.py
    test_fin_sources.py
    test_reference_update.py    # 低频/财务合并/交易日历/ETF K线自更新测试
```

Rust 采集器源码在 `tools/ashare_collector/`（构建产物不入库）。

## 使用

```bash
# 1) 构建 Rust 采集器（首次）
cd tools/ashare_collector && cargo build --release

# 2) 小样本 L2 采集 smoke
python tools/ashare_daily/collect_l2.py --date 20261221 \
  --codes 600519.SH,000001.SZ --workers 2 --out-root data/ashare_l2_raw

# 3) 全市场 L2 原始采集（股票池取官方 daily_forward 最新 <= date 分区）
python tools/ashare_daily/collect_l2.py --date 20261221 --workers 12

# 4) 单独生成 L1 数据集
python tools/ashare_daily/build_daily.py --date 20261221

# 5) L1 + L2 合并生成 l1_l2_factors（329 列）
python tools/ashare_daily/build_l2_daily.py --date 20261221 --workers 8

# 5b) 有 Wind L2 原始目录（每标的 行情.csv/逐笔成交.csv/逐笔委托.csv）时的高精度影子/日更
python tools/ashare_daily/build_l2_wind.py --date 20261218 \
  --wind-root D:/BaiduNetdiskDownload/20261218 --workers 12 \
  --output-dir temp/shadow_wind_20261218_v5

# 5c) 只读复核。检测到不一致或类型不同返回 1，--report 只写逐列统计
python tools/ashare_daily/audit_l1_l2.py --dates 20261218 --workers 8 --report temp/img.tsv
python tools/ashare_daily/audit_l1_l2.py --dates 20261218 --wind-root D:/BaiduNetdiskDownload/20261218 --report temp/wind.tsv
# 缺少原始逐笔时只能核对 L1 到合并表的映射
python tools/ashare_daily/audit_l1_l2.py --dates 20261207,20261208 --merge-only

# 6) 端到端日更（官方 daily_unadjusted 到位后执行；--collect 可先采 L2）
#    默认自动更新全部 26 个数据集：L1/L2 + 13 个低频/财务 + factor_dictionary/etf_factors
python tools/ashare_daily/run_daily.py --date 20261222 --collect --workers 8 --collect-workers 12

# 6b) 低频/财务/外部因子 + daily_unadjusted 单独自更新（默认只用本地缓存，--online 刷新远端）
python tools/ashare_daily/update_reference.py --date 20261222
python tools/ashare_daily/update_reference.py --date 20261222 --online
python tools/ashare_daily/update_reference.py --date 20261222 --datasets balance,income,dividend_factors
python tools/ashare_daily/update_reference.py --date 20261222 --no-write   # 只报告增量不落盘

# 6c) run_daily 在 daily_unadjusted 缺失时会自动从本地 TDX .day 生成；也可独立运行
python tools/tdx_day_to_quantdb.py --date 20261222

# run_daily 常用开关：--skip-reference / --skip-factor-dictionary / --skip-etf-factors

# 7) 与官方重叠日影子对比
python tools/ashare_daily/validate_daily.py --date 20261218 --dataset l1_l2_factors \
  --generated temp/shadow_20261218/dt=20261218/data.parquet \
  --out-json temp/shadow_20261218.json --out-md temp/shadow_20261218.md

# 8) 监控检查 & staging 清理演练
python tools/ashare_daily/check_daily.py --date 20261221
python tools/ashare_daily/cleanup_staging.py --keep-days 7

# 9) TDX 专业财务数据（gpcw*.zip）解析到官方 7 张财务表（默认写到 data/ashare_build/tdx_fin）
python tools/ashare_daily/build_tdx_financial.py \
  --datasets balance,income,cashflow,pershare_index,per_share,capital,holder_num \
  --announcements data/ashare_fin_cache/announcements.parquet
# 分红送配 + 复权因子（gbbq category 1/15 + official daily_unadjusted 前收盘）
python tools/ashare_daily/build_tdx_financial.py --datasets dividend_factors
# 需要直接覆盖官方目录时加 --write-quantdb（默认只写独立构建目录）

# 10) 多源核对（TDX / Tushare 本地 / EastMoney F10 对官方历史）
python tools/ashare_daily/validate_fin_sources.py --source tdx \
  --src-root data/ashare_build/tdx_fin --datasets all \
  --out-json temp/fin_validate_tdx.json --out-md temp/fin_validate_tdx.md
python tools/ashare_daily/validate_fin_sources.py --source tushare \
  --datasets balance,income,cashflow,pershare_index,holder_num
python tools/ashare_daily/validate_fin_sources.py --source eastmoney \
  --symbols 000001.SZ,600519.SH,000002.SZ
# 公告日期缓存（Tushare Pro token 从环境/.env 读取，不打印；可换 --provider eastmoney）
python tools/ashare_daily/fetch_fin_announcements.py --provider tushare_api \
  --start 20160331 --end 20260930
```

环境要求：
- `eltdx` 源码仓库位于相邻目录 `../eltdx`（`tools/ashare_collector` 的 Cargo path 依赖，与现有
  `tools/tdx_auto_download_and_sync.py` 一致）；`index_update.py` 依赖 `eltdx` 包可用。
- L2 凭证目录默认 `D:\l2capture`，可用 `--credentials` 或 `ELTDX_L2_CREDENTIALS` 覆盖；
- 不需要通达信桌面客户端运行。

## L2 逐值复核与可选加速

`audit_l1_l2.py` 在内存中回放原始行情。使用 `--report` 只写逐列统计，
不调用日更、合并写盘或因子字典生成。对照日期必须有独立的官方分区。
双侧空值计一致，单侧空值或存储值不等计差异，类型另查。发现差异返回 1。
复核工具拒绝带自建标记的参考分区。若旧 `provenance.json` 与当前文件的 SHA-256
不同，会提示核实替换来源。复核口径和跨日结果见[12 月 7 至 25 日复核](../../docs/l1_l2_factors跨日复核_20261228.md)。
使用 `--symbols-file` 可以逐日核对同一组 L2 标的，每行一个后缀式代码。L1 仍核对全天。

日更默认保留竞价后静态报价。历史回放若已确认当日少一条静态重复报价，
`audit_l1_l2.py`、`build_l2_daily.py` 和 `build_l2_wind.py` 可显式传入
`--auction-gap-ms START END`，区间为一分钟内的毫秒数，左闭右开。
只对指定的一个交易日生效。复现 12 月 18 日旧时钟用 `16100 18250`。
该时段每天可能不同，不应把旧值写入日更任务。

默认输入为逐笔和十档快照。股数恢复需要同日委托、成交、撤单及快照总量，
缺少委买卖总量的竞价快照若与估计时刻不符，仅在前后 100 毫秒内符合累计成交量、
买卖两侧手数且股数解唯一时恢复零股。无法验证时保留原手数换算值。Wind CSV 入口直接用其股数。
三条入口共用相关系数、协方差、盘口斜率和线性拟合的计算顺序。
委托流因子按毫秒和交易所委托号的十进制文本稳定排序，原始事件顺序仍供盘口回放使用。
Wind 文件同时缺少午休心跳且延伸到 15:01:30 之后时才重建快照网格。
其余 Wind 导出保留原始行，同一时间戳的多行也保留。

要复现 12 月 21、22 日的 Wind 逐值结果，使用 Windows x64、Python 3.11.9、
NumPy 1.26.4、pandas 3.0.6、SciPy 1.17.1（OpenBLAS 0.3.30 Haswell）。
回归用 SciPy 的 Householder 反射和 2×2 SVD，反射更新逐项融合乘加。
偏度与峰度用系统目录内 VC++ 2013 运行库 `msvcr120.dll` 的标量幂函数。
缺少 SciPy 时拟合回退到 NumPy，缺少该运行库时幂函数回退到系统数学库和 NumPy。
更换平台、BLAS 或使用回退路径后应重新逐值核对。复核不依赖额外下载的 BLAS 动态库。

完整 Wind 导出的 `--wind-root` 指向直接包含股票目录的那一层。以下只写核对报告。

```powershell
$env:PYTHONPATH = 'tools/ashare_daily;.'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
foreach ($day in '20261221', '20261222') {
    .venv/Scripts/python.exe tools/ashare_daily/audit_l1_l2.py --dates $day --workers 9 `
        --wind-root "D:/BaiduNetdiskDownload/$day/$day" --report "temp/wind_$day.tsv"
    if ($LASTEXITCODE -ne 0) { throw "Wind 逐值复核未通过 $day" }
}
```

长序列的融合乘加可直接用 Python。若机器有 Rust 编译器，可在本机执行以下
PowerShell 命令加速。动态库仅适用于当前平台和 CPU，不随仓库分发。
更新 `moments.rs` 后重新编译，新的 Python 进程会自动加载。

```powershell
$ref = 'tools/ashare_daily/ashare_daily/l2_ref'
rustc --crate-type cdylib -O -C target-cpu=native "$ref/moments.rs" -o "$ref/_moments.dll"
```

Linux 和 macOS 分别输出同目录的 `_moments.so` 和 `_moments.dylib`。

## 单独补齐 factor_dictionary

在项目根目录用 PowerShell 运行。日常只需重复执行 `--since`，已有影子分区会跳过。按日重算时用 `--date`。

日更默认使用 1,300 个自然日内有行情的股票。复核 20261124 至 20261217 的旧快照时，给构建和多日校验命令都加 `--universe-days 90`，只缩小股票池，保留完整滚动历史。该参数不会自动按日期切换。技术指标历史收盘价可辅助修复部分后复权日线，缺失时沿用日线修复结果，带自建来源标记的技术指标分区不作为独立复权依据。

```powershell
$env:PYTHONPATH = "tools\ashare_daily;."
.venv\Scripts\python.exe -m ashare_daily.factor_dictionary --since 20261221 --workers 5 --cache-size 8
.venv\Scripts\python.exe -m ashare_daily.factor_dictionary --date 20261218 --out-root temp/fd_check --workers 5 --cache-size 8
.venv\Scripts\python.exe tools/ashare_daily/validate_factor_dictionary.py --date 20261218 --src temp/fd_check/factor_dictionary/dt=20261218/data.parquet
```

- 默认写入 `data/ashare_build/reference/6_ml_datasets/factor_dictionary/dt=YYYYMMDD/data.parquet`。每行含股票代码、230 个基础字段（含日期）和 340 个公式字段。Parquet 元数据记录自建标记。官方分区仅用于独立校验。
- `--since` 从指定日期起扫描本地未复权日线，检查后复权日线、指数、估值和 L1/L2。缺失项列在 `pending`，此时退出码为 2。先按交易日顺序用 `run_daily.py` 准备上游，再重复补齐。历史缺口或公式计算失败会中止构建，原文件保持不变。
- `run_daily.py` 与 `update_reference.py --datasets factor_dictionary --date YYYYMMDD` 沿用 QuantDB 正式目录，默认跳过已有分区。若要等官方数据到达后比对，保持影子目录独立，可在全量日更时加 `--skip-factor-dictionary`。已写入自建标记的文件不能作为官方基准。
- 缓存上限默认为 900 个交易日，公式计算从目标日往前 1,300 个自然日的首个交易日开始。数据根目录、交易日列表或源文件更新时间变化会触发重建，手动刷新用 `--refresh-panel`。多日验证逐日独立加载面板，旧股票池可用 `validate_factor_dictionary_multiday.py --universe-days 90` 单独复核。

## 数据目录约定

- 原始 L2 staging：`data/ashare_l2_raw/dt=YYYYMMDD/{tck,img}/`（本地临时/短期保留，不进 26 个官方
  数据集清单，不写入 `data/quantdb`）
- 官方/自建最终数据集仍写入 `data/quantdb/...`（L1/L2 因子 + provenance.json / run_manifest.json）
- 参考：`docs/A股数据自建日更方案.md`、`docs/P0_数据源探测结果.md`、`docs/A股因子口径清单.md`、
  `docs/P1_L1数据日更进展.md`、`docs/P3_L2因子引擎进展.md`、`docs/P4_影子运行与切换Runbook.md`

## 各阶段状态

- 26 数据集自更新：`run_daily.py` 已覆盖日更 11 个 + 低频/财务 13 个 + 外部因子快照 2 个（`reference_update.py` / `update_reference.py`）；`daily_unadjusted` 由 `tools/tdx_day_to_quantdb.py` 更新。官方历史行只读保留，新 key 增量合并。
- P1：L1 日更工厂已落地并生成 20261221 全市场分区（119 列 `l1_factors` 等 8 个数据集）。
- P2：Rust L2 采集器已完成全市场单日实测；staging 清理、校验、监控脚本齐备。
- P3：211 列 L2 因子引擎已实现；公式来源已定位到归档 `scripts/l2_alpha300_factors.zip`（12 个模块）并接入 `l2_ref/`，与官方 20261218 全市场逐列对照（详见进展文档）；`.img` 快速路径已补齐官方午休/盘后行集并修正 SZ `U` 委托类型，`build_l2_elths.py` 支持 .img 行集 + elths 精确股数覆盖。
- P4：影子对比、provenance/manifest、健康检查与切换 runbook 已提供，待连续影子运行后选定 T0。
