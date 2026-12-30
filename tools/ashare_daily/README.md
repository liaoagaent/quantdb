# tools/ashare_daily

A 股数据自建日更的独立代码包（放在项目内，独立于官方 QuantDB 同步链路）。

**L1/L2 日更默认采用纯通达信 v2 分组时钟和静态权重**。见[日更输入、历史缓存及官方分区保护](#通达信日更与历史时钟缓存)。
Wind 只供独立复核，日更无需下载、解压或保留 Wind 数据。

## 26 源收盘日更

更换模型或执行机器时，参照[26 源日更与两融监测迁移手册](../../docs/26数据源日更任务迁移手册.md)。其中列有三个长期任务、两项限期观测、只读预检和切换步骤。

日常运行使用本对话的三个 Codex 内置任务。运行时需保持本机及 Codex 在线，
并备好下文列出的本地通达信输入。入口 `scheduled_daily.py` 每次只执行一个阶段，
按上海时间查询自建库交易日历。休市日直接退出，日历超出覆盖范围时报错。

| 北京时间 | 阶段 | 执行内容 |
|---|---|---|
| 18:00 | `close` | 更新股票日线、ETF 行情，保存当日概念和行业快照。原料就绪后运行 26 源日更 |
| 22:50 | `retry` | 重新核验当日结果。已通过或只待两融时跳过重算，否则补查输入并继续构建 |
| 次一交易日 09:05 | `margin` | 回补已披露的两融，使用原日来源记录重新验收，不重新生成 L1、L2 和字典 |

两个晚间阶段也会复查前三个交易日的两融。新两融分区需逐市场覆盖沪深北各自至少
90% 的合资格股票。回补后保留其他数据源的错误，更新所属日的运行报告、验收报告
和包含该日的最新汇总。正式日更与五日两融可见时间观测分别执行。

股票日线、概念和行业归档就绪后，检查 `D:/softwore/mpv` 和 `D:/softwore/tdx`
的 `T0002/hq_cache/gbbq`，优先采用前者当天更新的非空文件。缺少输入时记录
`waiting_inputs`，避免将旧快照写进不可覆盖的合并因子。两个晚间阶段共用
`refresh_daily.py` 的文件锁和验收规则。阶段记录为 `_audit/{阶段}_dt={执行日}.json`。
`pending_margin` 只用于当日 25 项通过、唯一待补项为未披露两融的情况。
两种等待状态均返回非零。只有运行和验收报告都通过且核验 26 项，才算全部交付。

```powershell
# 只查看当前交易日及两融回查范围。手动执行相应阶段时去掉 --plan
.venv\Scripts\python.exe tools/ashare_daily/scheduled_daily.py --phase close --plan
.venv\Scripts\python.exe tools/ashare_daily/scheduled_daily.py --phase retry --plan
.venv\Scripts\python.exe tools/ashare_daily/scheduled_daily.py --phase margin --plan
```

### 手动补跑

仓库根目录下运行。使用带有 `filelock` 的项目 Python 环境。入口默认使用独立库
`data/ashare_build/daily`，原始逐笔和十档快照共用 `data/ashare_l2_raw`。
保留 `data/quantdb` 做周更对照。首次使用须先准备交易日历、历史参考表、股票复权与估值、
指数、ETF 和因子历史。当前自建库已保留字典的 900 个交易日窗口和 ETF 全历史。

```powershell
# 只看本次要处理的交易日
.venv\Scripts\python.exe tools/ashare_daily/refresh_daily.py --plan

# 盘后执行，指定与日线目录不同的通达信除权原件
.venv\Scripts\python.exe tools/ashare_daily/refresh_daily.py --gbbq-path D:/softwore/mpv/T0002/hq_cache/gbbq

# 按交易日顺序复跑指定区间，复用已采的 L2 和本地 ETF 输入
.venv\Scripts\python.exe tools/ashare_daily/refresh_daily.py --start 20261228 --through 20261230 --no-collect --cached-etf
```

默认按上海时间选已收盘的交易日，跳过非交易日。先更新原料、参考数据与 L1，按同日 L1 股票池取 TDX，
验证无成交快照后构建 329 列并回写两项资金流排名，再生成 571 列字典。L2 缺料时保留失败信息，
继续独立的 ETF、证券快照和两融任务。历史重试先使用同日概念归档，缺档时可在
`2_base_sector/sector_concept/baseline/dt=YYYYMMDD.parquet` 放已核实日期的周更底表，
只取不晚于目标日的版本，检查仍报当天概念未核实。

- 运行前同步本机 TDX 股票日线、专业财务包、公告日期、除权和当日板块文件。
  日常模式会联机请求缺失的 ETF 行情、指数、板块配置包、L2 与两融。使用 `--online`
  可同时刷新远端财务等参考输入。`--no-collect --cached-etf` 仍允许指数及两融按缺口联网。
- `--margin-lookback` 默认回查此前 3 个交易日的缺失两融。未发布保留待补，接口报错单独记录。
  回补写入真实所属日。重跑历史日期可更新当日验收报告。
- `_audit/run_dt=日期.json` 记录来源和每步结果，`check_dt=日期.json` 逐个核验 26 项，
  `latest.json` 汇总本次区间。退出码 0 要求全区间交付通过，失败和待补返回非零。
  核验包含 L1 与合并表共用的 116 个数值字段、字典承接的 229 个字段和 TDX 活跃股票集合。
  逐值复核另用官方重叠日。日更入口不会自动开启市场调度或切换训练、推理的读库。

## 两融首次可见时间监测

独立观测沪深北交易所、Tushare 和东方财富。每个市场比较对应交易所和两家数据商。
按数据所属日开始，用自建库交易日历确定次一交易日。仅由 Codex 内置任务调度，
运行期间需保持本机和 Codex 在线。Tushare 读取
用户环境或项目 `.env` 中的 `TUSHARE_TOKEN`。监测不修改正式分区，也不触发市场同步。

```powershell
# 查看日期配对，或从已有记录重建报告。两个命令均不联网
.venv\Scripts\python.exe tools/ashare_daily/watch_margin.py --first 20261230 --sessions 5 --plan
.venv\Scripts\python.exe tools/ashare_daily/watch_margin.py --first 20261230 --sessions 5 --report

# Codex 在数据日夜间采一次，在次一交易日早上前台连续采样
.venv\Scripts\python.exe tools/ashare_daily/watch_margin.py --first 20261230 --sessions 5 --probe
.venv\Scripts\python.exe tools/ashare_daily/watch_margin.py --first 20261230 --sessions 5 --watch
```

`--probe` 仅执行一轮。`--watch` 仅在次一交易日 07:40–09:15 运行，每分钟采样，
已取得全部对应市场首批有效数据的渠道停止查询。全部渠道见数或窗口结束后退出。
命令自身不注册调度，也不启动常驻服务。缺测时保留实际观测时间。

结果存放在 `data/ashare_build/daily/_audit/margin_watch/{起始日}_{交易日数}/`。
`report.md` 列出逐日结果、累计领先次数和明细。日期目录下每轮 JSON 留存请求起止时间、
分市场数量和错误类型。交易所校验首页及交易日期，记录服务端总数，数据商核验全部页。
数量包含基金等证券。只有首次数量一致且另两家在该渠道首次成功后仍明确返回过空表，
才判定领先。错误和漏采均不算空表，接口记录的生成时间也不能代替实际可见时间。

## 逐值验收全部 329 列

以 [329 列复核](../../docs/l1_l2_factors全表复核_20261230.md) 为最新进度。
`audit_full_l1_l2.py` 在内存中复算通达信 v2 的 211 个因子，将当日逐笔净流入交给
独立 L1 公式计算 116 个因子，核对代码、日期和股票集合，再逐列比较。
只写统计 TSV。缺股票、重复代码、日期错误或列结构不符会中止。
单侧空值、末位差异、类型差异和零的符号差异均不通过。只有所有日期的 329 列都通过才返回 0。

```powershell
$env:PYTHONPATH = 'tools/ashare_daily;.'
& .venv/Scripts/python.exe tools/ashare_daily/audit_full_l1_l2.py `
    --dates 20261225 --raw-root data/ashare_l2_tdx_v2_20261229 `
    --tdx-concepts D:/softwore/tdx --workers 8 --report temp/full_329_20261225.tsv
```

在全表或独立 L1 复核中，`--tdx-concepts` 从指定通达信目录直接重建概念成员。
仅同名、同代码、成员为空的板块可从 `spblock.dat` 补读，并与 `specgpext.txt` 有效证券取交集。
此参数一次只验一天，需自行确保缓存属于该日。报告保留排序去重后的概念代码、股票代码对的
CSV 摘要。省略参数时可使用逗号分隔的多个日期，成员来源及回退规则见下文。

跨日验收建议每个交易日写一份独立报告，避免后续输入缺失时丢掉已跑完的统计。
`summarize_full_l1_l2.py` 核对每个交易日的 329 个字段、来源、差异计数、类型和符号标志，
重新检查本地参考文件的摘要、日期及股票数。文件替换、漏日、漏列或重复列将中止汇总。
`fields.tsv` 给出逐列各日差异及交集，`sessions.tsv` 保留逐日摘要和来源。
日期列只计非相等值，`all_equal` 还要求所有日期的类型及零符号检查通过。

```powershell
$days = '20261218','20261221','20261222','20261223','20261224','20261225'
$reports = foreach ($day in $days) {
    $path = "temp/full_329_$day.tsv"
    $extra = @()
    if ($day -eq '20261225') { $extra = @('--tdx-concepts', 'D:/softwore/tdx') }
    & .venv/Scripts/python.exe tools/ashare_daily/audit_full_l1_l2.py `
        --dates $day --raw-root data/ashare_l2_tdx_v2_20261229 `
        --workers 8 --report $path @extra | Out-Host
    if ($LASTEXITCODE -notin @(0,1) -or !(Test-Path -LiteralPath $path)) { throw "缺少 $day 复核报告" }
    $path
}
& .venv/Scripts/python.exe tools/ashare_daily/summarize_full_l1_l2.py `
    --days $days --reports $reports --output temp/full_329
```

单日和汇总脚本发现数值差异时退出码均为 1。使用新的输出路径以免误读上轮结果。
25 日示例只适用于已核对日期及成员摘要的通达信目录，后续更新过的客户端不能充当旧快照。

## 独立复算 L1 公式

[12 月 18 至 25 日复核](../../docs/l1_l2_factors公式与时钟复核_20261230.md)区分 L1 合并、L1 独立重算、Wind 回放和通达信回放。
后续同通道修正、指数日历和增量复核见[第二次复核](../../docs/l1_l2_factors同通道复核_20261230.md)。
`audit_l1_formulas.py` 从日线、估值、公告、板块和当日 TCK 重算 116 列，另验净流入。
计算时禁用历史 L1 继承和当日合并表回读，算完才打开参考分区。只写复核统计，有差异返回 1。

```powershell
$env:PYTHONPATH = 'tools/ashare_daily;.'
& .venv/Scripts/python.exe tools/ashare_daily/audit_l1_formulas.py `
    --dates 20261225 --raw-root data/ashare_l2_tdx_v2_20261229 `
    --workers 6 --report temp/l1_formulas.tsv
```

概念成员优先读取 `2_base_sector/sector_concept/history/dt=YYYYMMDD.parquet`。
没有同日归档时使用 `sector_members.parquet`，报告记录文件名及 SHA-256。
行业优先使用首次 L1 计算前保留的 `2_base_sector/instrument_detail/industry_history/dt=YYYYMMDD.parquet`，
其次使用 `2_base_sector/instrument_detail/history/dt=YYYYMMDD.parquet`，最后回退到主表。
初算和收盘后净流入刷新使用同一选择规则。用最新成员表回算过去日期有前视风险。

正常执行 `update_sector_concept` 时，在追加旧表前校验通达信源。两份当日文件
`infoharbor_block.dat`、`specgpext.txt` 的上海本地修改日必须等于目标日，
`tdxzs3.cfg` 和 `spblock.dat` 可来自上一交易日。根据交易日历核验“昨日”板块日期，
同时检查目录及成员数量、两个空板块的补充来源和读取前后文件摘要。
`concept_archive.status` 为 `ready` 表示只读检查通过，`archived` 表示归档完成，
`exists` 表示保留原档，其余状态说明未归档原因。文件时间只能辅助判断版本。
归档仅保存本地概念和风格行，保留已有成员的合并表仍按旧规则维护。
复核工具不写历史快照或正式分区。

板块日更优先检查 `--tdx-root`。当两份当日文件缺失或过期时，检查
`QM_TDX_SECTOR_ROOT` 指定的备用通达信目录。未指定备用目录且使用默认根目录时，
也会检查同级 `mpv/T0002/hq_cache`。两份当日文件必须来自同一目录。
若仅缺板块配置，可用 `QM_TDX_ZHB_ZIP` 指定原始 `zhb.zip`，也可直接使用行情缓存内的包。
显式指定包时不会自动替换它。仅在上海当日运行且开启 `--online` 时，才从通达信
7709 下载缺失的配置包，核对服务端长度、MD5、所需成员的 CRC 和原始日期。
正式写入时会将下载包缓存在 `QM_FIN_CACHE_DIR/tdx_sector/YYYYMMDD/` 供离线重试。
解包使用临时目录，不修改客户端文件。无成员且日期留空的“昨日”板块可跳过日期检查，
仍需其他“昨日”板块证明上一交易日。历史补算需要该日原件或已有归档。

行业归档与概念归档分别记录结果。在 L1 之前用 `tdxhy.cfg` 与当日 `specgpext.txt` 核对
行业代码，要求覆盖当日已存在的不复权及后复权日线股票并验证交易日及读取前后摘要。
允许 `tdxhy.cfg` 在上一交易日更新。已有当日完整证券表时不再建独立映射。
首次计算后才生成的完整证券表不会覆盖已冻结的映射。日更报告的 `industry_archive`
和 `concept_archive` 均要核对，使用回退表的结果不能证明使用了当时的成员。

`audit_l1_value_order.py` 分别计算原全数组累加和按交易所分段累加的结果。
自指定日期起对照合并表，之前对照独立 L1。输入 EP、BP 或股票池有差异的日期会标明原因。
发现差异或有不可比日期时退出码为 1。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_l1_value_order.py `
    --start 20260831 --end 20261225 --combined-from 20261218 `
    --report temp/value_order.tsv
```

`audit_l1_market_axis.py` 固定行业均值，只改变全市场均值归约时保留空位的历史长度。
此项筛查用后复权日线和独立 L1，未补分钟线占位股。股票池不符或个股 20 日动量不符的日期单独列出。
`strength_diff` 标记行业强度差异，`fixed` 和 `introduced` 分别统计相对当日股票池修正和新增的差异。
最终验收仍使用上面的 329 列合并表。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_l1_market_axis.py `
    --start 20250102 --end 20261225 --windows 50 60 75 90 120 250 `
    --report temp/market_axis.tsv
```

`audit_industry_order.py` 用同一套后复权日线生成 20 日收益，核验小行业能否用固定顺序
复现标准差。只保留原始收益与独立 L1 个股动量相同、同行业离散度相同且不在缩尾边界的样本。
分组键包括完整成员集合。输出的是每组的行业日计数，不输出推测的排序，不用于预测。
`min_fixed_order` 表示在整个窗口只用一种顺序时最少错几天，`unreachable` 表示
即使每天任意换序也无法重现的天数。两项统计都不计入合并表验收。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_industry_order.py `
    --start 20250102 --split 20261102 --focus 20261218 --end 20261225 `
    --report temp/industry_order.tsv
```

`audit_concept_bars.py` 核验成员表对应的交易量和成交额。以下命令使用已有板块日线缓存。
首次采集可指定 `--fetch` 和全新 TSV 文件名，调用 eltdx 普通行情接口的最近 60 根日线。
缓存列为 `code,day,volume,amount`，成交量单位为手，成交额单位为元。最近窗口以外需要保留旧缓存。
仅在显式传入 `--raw-root` 时，才额外用补齐的历史候选名单及 TCK 净流入复算十个概念字段。
若输入文件跨日，结果只供诊断。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_concept_bars.py `
    --days 20261222 20261223 --tdx-root D:/softwore/tdx `
    --archive data/ashare_build/reference/2_base_sector/sector_concept/sector_members.parquet `
    --bars temp/qm6_boards.tsv --output temp/board_check `
    --raw-root data/ashare_l2_tdx_v2_20261229 --workers 6
```

`audit_dynamic_boards.py` 只从前六个交易日的不复权行情及本地 Tushare 的
`limit_list_d`、`top_list` 估算十个板块。当天股票行情、板块日线和指定归档仅用于事后评分。
`--compare-base` 在固定成员表的副本上替换十组并核对概念个数。额外传入 `--raw-root`
时从 TCK 重建净流入，复算全部十个概念字段。跨日借用其他板块的结果仅供归因。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_dynamic_boards.py `
    --days 20261214 20261215 20261216 20261217 20261218 20261221 20261222 20261223 20261224 20261225 `
    --bars temp/qm6_boards.tsv --tushare D:/tushare-data `
    --archive 20261222 data/ashare_build/reference/2_base_sector/sector_concept/sector_members.parquet `
    --archive 20261225 data/quantdb/2_base_sector/sector_concept/sector_members.parquet `
    --compare-base data/quantdb/2_base_sector/sector_concept/sector_members.parquet `
    --output temp/board_rules
```

板块日线缓存需包含这十个日期。仅做六日 TCK 复核时将 `--days` 改成上述最后六日，
再加 `--raw-root data/ashare_l2_tdx_v2_20261229 --workers 4`。输出的是核验统计。

### 复核板块成员日期和成交额归约

`audit_concept_history.py` 仅供历史试算。它用独立的板块行情选择整份名单，
报告中 `later_input=True` 表示至少一份名单输入文件晚于复算日。文件时间不能证明真实生效时间。
对照试算不会写入成员归档、因子分区或 329 列验收结果。

下面的 `--bars` 使用上文的板块日线缓存。首次采集 5 分钟板块行情可加 `--fetch`，
需使用不存在的 `--intraday` 文件名。每个板块只取最近 680 根，按原接口的 `bar_time="start"` 读取，
实测首尾为 09:35 和 15:00。超出窗口须保留原始缓存。日线及 5 分钟缓存都需要覆盖目标日。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_concept_history.py `
    --days 20261218 20261221 20261222 20261223 20261224 20261225 `
    --tdx-root D:/softwore/tdx --bars temp/qm6_boards.tsv --intraday temp/qm11_intra.tsv `
    --archive data/ashare_build/reference/2_base_sector/sector_concept/sector_members.parquet `
    --raw-root data/ashare_l2_tdx_v2_20261229 --workers 6 --output temp/concept_history `
    --holdout-start 20260521 --tushare D:/tushare-data --vintage-start 20261207
```

- `boards.tsv` 和 `selection.tsv` 保留各板块的量额及涨跌家数核验、整份名单的分数、来源和摘要。
- `--raw-root` 从 TCK 复算十个概念因子，输出 `factors.tsv`。平铺求和与每 48 只股票分段求和
  共用同一份名单及分子。任一分段结果不等时退出码为 1。
- `--holdout-start` 固定两份名单，分别重算更早的独立 L1 成交额占比。股票池不匹配的日期在
  `holdout.tsv` 中单列。去掉此参数可跳过早期筛查。
- `--vintage-start` 和 `--tushare` 一起启用动态板块日期对照。每个候选日仅用对应日以前六个交易日的
  原始数据建十个板块。`vintages.tsv` 中也记录了晚于核验日的对照日期，任何评分均不回流到名单选择。

### 四个风格板块与十个概念因子

`audit_style_boards.py` 先按上一交易日可见的信息构造四个板块，再打开当天的原始行情和历史名单。
仅查板块时只取 15:00 的涨跌家数及日量额，不用早一根价格填收盘。未传成分归档的日期
在 `boards.tsv` 中留空 `missing` 和 `extra`。板块量额吻合并不代表逐股相等。

```powershell
$oldMembers = 'data/ashare_build/reference/2_base_sector/sector_concept/sector_members.parquet'
$newMembers = 'data/quantdb/2_base_sector/sector_concept/sector_members.parquet'
$days = '20261218','20261221','20261222','20261223','20261224','20261225'
& .venv/Scripts/python.exe tools/ashare_daily/audit_style_boards.py `
    --days 20261214 20261215 20261216 20261217 @days --tushare D:/tushare-data `
    --bars temp/qm6_boards.tsv --intraday temp/qm11_intra.tsv `
    --tdx-root D:/softwore/tdx --down-img data/ashare_l2_tdx_v2_20261229 `
    --archive 20261222 $oldMembers --archive 20261225 $newMembers --output temp/style_boards
& .venv/Scripts/python.exe tools/ashare_daily/audit_style_boards.py `
    --days @days --tushare D:/tushare-data --tdx-root D:/softwore/tdx `
    --bars temp/qm6_boards.tsv --intraday temp/qm11_intra.tsv --base-archive $oldMembers --check-lag `
    --raw-root data/ashare_l2_tdx_v2_20261229 --workers 6 --output temp/style_replay
```

第一条命令的 `--down-img` 在原有十四组上另试昨日跌停和昨曾跌停，只比较
`concept_diversity` 并输出 `diversity.tsv`。去掉该参数可完全跳过因子读取。
第二条命令的 `--check-lag` 将十四组中前后两天成员不同的板块单独汇总。按每个五分钟时点
分别计算上涨、下跌家数的绝对差，再把各板块误差相加。输出 `clocks.tsv`，其中两列
`*_daily` 是日量额通过数，每天只计一次。只查时点可去掉 `--raw-root`、`--workers`、
`--base-archive` 和 `--tdx-root`。时点核验要求当天个股和板块均有完整 48 个时间槽。

第二条命令复算全部十个概念因子。每个交易日重建一次 TCK 净流入，候选方案全部算完才读参考分区。
`factors.tsv` 的 `add_four` 固定本地成员表和原有求和顺序，比较刷新十组及十四组的差别。
`refresh_all` 沿用上节整表筛选和每 48 股分段求和，比较不刷新与刷新十四组。
两项都统计 `fixed` 和 `introduced`，有差异时返回 1。两种试算都可能包含跨日成员，
不得复制到日更目录。两个试算有重叠，不能相加。

若只核对两组跌停板块，以下命令不打开任何因子分区。原始 IMG 缺失时，用前一日的
跌停标签或 14:51 至 15:00 十根分钟收盘价估计封板状态。某日有 IMG 时，也记录
隐藏盘口后该方法的错判。在两行板块记录中，同一天的 `img_checked`、`proxy_used`、
`proxy_errors` 和 `proxy_error_symbols` 重复展示，汇总需先按交易日去重。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_limit_down_boards.py `
    --days 20261214 20261215 20261216 20261217 @days --tushare D:/tushare-data `
    --raw-root data/ashare_l2_tdx_v2_20261229 --bars temp/qm6_boards.tsv `
    --archive 20261222 $oldMembers --archive 20261225 $newMembers --output temp/limit_down.tsv
```

### 补齐收盘盘口并复核 23 个动态组

以下命令沿用上文的 `$days`、`$oldMembers`、`$newMembers` 和两个行情 TSV。
运行 `audit_limit_down_boards.py` 加 `--book-report` 可先找出缺失盘口。
采集器只请求缺失的 IMG，补充目录单独存放。主目录文件存在但校验异常时直接报错。

```powershell
$raw = 'data/ashare_l2_tdx_v2_20261229'
$allDays = @('20261214','20261215','20261216','20261217') + $days
$boardArgs = @('--tushare','D:/tushare-data','--bars','temp/qm6_boards.tsv',
    '--archive','20261222',$oldMembers,'--archive','20261225',$newMembers)
& .venv/Scripts/python.exe tools/ashare_daily/audit_limit_down_boards.py @boardArgs `
    --days @allDays --raw-root $raw --output temp/down_before.tsv --book-report temp/down_sources.tsv
Import-Csv -LiteralPath temp/down_sources.tsv -Delimiter "`t" |
    Where-Object source -eq 'proxy' | Group-Object source_day | ForEach-Object {
        $symbols = ($_.Group.symbol | Sort-Object -Unique) -join ','
        & tools/ashare_collector/target/release/ashare-collector.exe l2 --date $_.Name `
            --codes $symbols --out-root temp/qm15_raw --kinds img --workers 2 `
            --timeout-ms 8000 --delay-ms 125 --retries 1
        if ($LASTEXITCODE -ne 0) { throw "补采失败 $($_.Name)" }
    }
& .venv/Scripts/python.exe tools/ashare_daily/audit_limit_down_boards.py @boardArgs `
    --days @allDays --raw-root $raw --extra-img temp/qm15_raw --require-img `
    --output temp/qm15_down.tsv --book-report temp/qm15_books.tsv
$styleArgs = $boardArgs + @('--tdx-root','D:/softwore/tdx','--intraday','temp/qm11_intra.tsv',
    '--down-img',$raw,'--extra-img','temp/qm15_raw')
& .venv/Scripts/python.exe tools/ashare_daily/audit_style_boards.py @styleArgs `
    --days @days --require-img --base-archive $oldMembers --raw-root $raw `
    --workers 6 --output temp/qm15_replay
& .venv/Scripts/python.exe tools/ashare_daily/audit_movement_boards.py @styleArgs `
    --days @allDays --extremes --vintages --close-only --output temp/qm15_votes
& .venv/Scripts/python.exe tools/ashare_daily/audit_movement_boards.py @styleArgs `
    --days @days --extremes --vintages --raw-root $raw --workers 5 --output temp/qm15_final
```

`--require-img` 禁止用分钟线代替盘口，仍计算代理结果作对照。`audit_style_boards.py` 同传
`--down-img` 和 `--raw-root` 会在十列配对表中增加 `add_down`。
`audit_movement_boards.py` 强制完整盘口，增加五个强弱及振荡组，`--extremes` 再增加高低点两组。
只核验板块可去掉 `--raw-root` 和 `--vintages`。十日扩展用 `--close-only`，因 15 日缺 11:30 五分钟槽。
六日完整试算先构造候选，按原始逐笔重算资金流，最后打开参考，发现不同值返回 1。

`--vintages` 需要两个按日期标注的归档，检查旧表和本地通达信文件的时间戳。
候选板块只取旧表补空板块或直接解析本地表，新归档只做七组成员核验。未传 `--raw-root` 时，
`vintages.tsv` 比较整表和全部刷新后的概念个数。传入后输出十列复算和整表选择依据。
`all_local` 固定本地表并刷新 23 组，`all_selected` 刷新行情得票较高的整表，
`future_only` 仅当该表的核心文件晚于回算日才刷新，`vs_local` 将此方案与本地原表直接配对。
后面三项的选表版本用 48 股分段分母。文件时间只能暴露前视风险。严禁把回看试算当作点时可用名单。

## 只用通达信复算 L2

独立复算只读同一交易日的 TDX `tck`、`img` 和本地因子定义。股票范围默认取两类文件代码的并集。
若整只股票的两类文件都缺失，并集无法发现它。可传入预期股票列表，或指定 `--compare`
在当日计算结束后检查对照分区的股票集合。没有对照时只报告实际覆盖，不能推定全市场齐全。

```powershell
$env:PYTHONPATH = 'tools/ashare_daily;.'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
& .venv/Scripts/python.exe tools/ashare_daily/audit_tdx_only.py `
    --dates 20261221 --raw-root data/ashare_l2_raw --workers 6 `
    --report-dir temp/tdx_only
```

- 默认不访问 L1、Wind、同花顺或参考分区，不传入外部时间表，不写因子分区。
  `inputs_YYYYMMDD.tsv` 记录每股输入哈希、实报、逐笔恢复、时钟推算的行数及时间摘要。
  `tdx_YYYYMMDD.json` 记录实际范围、无成交列表及当次结果摘要。
- 仅当显式指定 `--compare` 时，当日结果全部算完才打开参考分区，
  追加 `compared_YYYYMMDD.tsv`，逐列统计值、单侧空值和类型差异。有差异返回 1。
  固定样本可加 `--symbols-file docs/l1_l2_factors跨日样本_20261228.txt`。
- 新版采集请使用独立原始目录，复算时加 `--require-v2`，所有选中股票（含无成交）均要求
  `img` 为 v2。`tck` 的格式版本仍为 1。版本号不证明采集时间，请保留采集清单。
  逐股报告包含盘口有效股数档数、非整手档数、原始时间回退次数及实际使用的相位和偏移。
  `offset_ms` 由当天同股逐笔与快照累计量估计，不能当作服务端提供的毫秒时间。
- 旧 v1 快照仍需用同源逐笔恢复余股。v2 直接保留有效的原始股数。
  缺少时钟实报时沿用已有分市场推算规则。静态行位置可能偏离其他供应商，独立复算不承诺逐值一致。

### 同源时钟复核

`audit_tdx_only.py --shared-tdx-clock` 和 `build_l2_daily.py --shared-tdx-clock --output-dir <独立目录>`
共用同一套快照重建逻辑。两者都要求全部快照为 TDX v2。构建时禁止与手工
`--auction-gap-ms` 叠加。正式日更在分组时钟的基础上再计算静态权重。复核不读 L1，合并表构建仍需 L1。
计算不读取 Wind、THS、因子参考值或日期特例。只有复核命令的 `--compare` 在当日计算完成后读取参考分区。

- 深市逐笔恢复独立于分组选项。对完整 v2 十档和总量记录，至少 100 个连续交易时刻的
  成交量、买卖总量都须符合逐笔回放，才尝试细化偏移。只处理同一连续时段内相邻原始记录
  间隔 6 秒至不足 60 秒、两端都在三秒网格且中间只有一个时段含事件的情况。
  拟合区间内每个三秒边界对应的逐笔位置必须唯一，
  两端买卖十档须逐值一致。总量不变但档位改变也要检查。若同一侧多个可见价格的委托被撤销后
  等量补回，只有逐档净量为零且新增与撤销笔数不同，才按委托笔数变化恢复。原有保守恢复逻辑保留。
- 沪市延后一秒且拟合偏移小于 200 毫秒的压缩快照，用同一延后标志判断盘前起点。
  沪市分组只共享时刻，始终用本股量价。盘中按盘前 30 秒相位分组，至少三只股票，
  两个相邻秒各占至少 5%，每只至少有 100 个实报时刻与组员重合。实报冲突则放弃整组。
- 沪市的午休边界与连续交易主时钟分开判断。上午开盘、尾盘集合竞价起点同时落到整秒，
  且偏移处在下一秒前最后 10 毫秒时，检查 13:00:02 之前是否应补一帧。11:30:00 已有实报时，
  也可能存在 11:30:02 的静态行，需要延后时钟、盘前相位和 11:30:32 实报共同支持。
- 竞价和盘后还要求沪股上午主时钟延后一秒且拟合偏移相同。每一时刻需另外两只实报一致，
  无反向实报，只移动已有的推算行一秒，不能越过相邻行。保留成交、实报和逐笔恢复行。
- 午休 12:55:00 的修正属于经验推断。仅检查沪市非延后、相位零、偏移在 [350,450) 毫秒的组。
  区间内出现该时刻实报，或午休与等待期实报有相位冲突，整段放弃。
  同偏移至少三只股票有午休实报，其中至少一只还有等待期实报，允许同偏移的静默股票沿用。
  本股该时刻为零成交推算行且前中后静态字段完全相同，才去掉这一条重复行。
- 对沪市 12:53:08 和 12:55:15 两个边界，按当日通道、相位和逐笔支持的毫秒区间判断。
  只有相邻两条推算行相隔 60 秒、盘口完全一致且均无成交时才补中间一拍。不同股票只共享时刻。
  通道稳定、接近整秒的延后组还会检查盘中偶发提前一秒的同伴实报和收盘后相邻两拍。
  若首拍在同通道同相位内得到两股以上实报支持，后续某拍只有一只首拍见证股晚一秒实报，
  可限定在毫秒跨度不超过 20 的组内移动该拍的推算行。出现反向实报则保留原时刻。
  `channel_members`、`lunch_added_second`、`lunch_witnesses` 记录同通道组、补入秒数和证据股票。
- 沪市非延后股的上午记录至少 100 条且至少 95% 符合盘前主相位。若午休首个静态时刻的实报
  早一秒，或午休无实报但 09:25 后首个静态时刻有提前一秒的实报，且两段无冲突，
  采用提前相位推算竞价后等待期和午休末行。只有同股 15:30 之后也有对应的提前实报且
  无原相位实报时，才联动调整盘前、其余午休和盘后的推算时刻。收盘后第一分钟单独核对。
  15:30 只提供时钟证据，不进入因子计算。
- 09:26 至 09:30 前逐一核对原生时刻，缺失则报错，不能凭零成交或压缩缺报删行。
  `wait_reported_ms`、`wait_clock_ms` 分列实报和推算时刻，单位为自午夜起的毫秒。
- 分组取决于所选股票范围。报告的 `clock_members`、`shared_clock_moves`、
  `call_moves`、`post_moves`、`lunch_omitted` 和 `replayed_ms` 记录组员、移动次数、
  午休去重和逐笔恢复时刻。复现时须保留相同范围和原始文件哈希。
  固定样本和全市场可能形成不同分组，须分别验证。

## 用 Wind 时刻重采样通达信的静态盘口

当目标是复现参考分区的 39 个微观结构因子时，可以单独使用 `tdx_wind_clock`。
需要同日通达信 v2 全市场快照、逐笔，以及 Wind 的 `<股票代码>/行情.csv`。
Wind 只提供标的、日期和采样时间，价格、十档、成交和委托全部取自通达信。
本模式不改纯通达信日更，也不回写 L1 或任何正式因子分区。
逐日、逐列结果及 17 日补帧对照见[39 个 L2 因子复核](../../docs/l1_l2_20261230/wind_clock/README.md)。

### 先核验新到的行情文件

`--session` 的第二个参数指向直接包含股票目录的那一层。可重复传入不同交易日。
`--check-only` 按 TDX 原始文件清单逐股校验新格式 Wind 时钟，缺文件或格式异常时退出码为 1。
它不计算因子，也不读参考表。查看 `coverage_YYYYMMDD.tsv` 的 `error` 列定位问题。

```powershell
$env:PYTHONPATH = 'tools/ashare_daily;.'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$raw = 'data/ashare_l2_tdx_v2_20261229'
$wind = 'D:/BaiduNetdiskDownload/20261225/20261225'
& .venv/Scripts/python.exe tools/ashare_daily/audit_wind_clock.py `
    --raw-root $raw --session 20261225 $wind --workers 4 `
    --check-only --report-dir temp/wind_check
```

核验代码、交易日、整秒和严格递增顺序，按沪深分别检查等待期及午休条数，
检查上下午每半小时覆盖与收盘锚点。覆盖检查基于本批文件的特征，无法证明每个时间点都完整。
新格式必须含午休，末拍不晚于 15:01:30。任一时钟不合格时，混合构建会中止，不自动换源。

### 全市场逐值复核

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_wind_clock.py `
    --raw-root $raw --workers 8 --report-dir temp/wind_replay `
    --session 20261221 D:/BaiduNetdiskDownload/20261221/20261221 `
    --session 20261222 D:/BaiduNetdiskDownload/20261222/20261222 `
    --session 20261223 D:/BaiduNetdiskDownload/20261223/20261223 `
    --session 20261224 D:/BaiduNetdiskDownload/20261224/20261224 `
    --session 20261225 $wind
```

复核从当日 TCK 和 IMG 的并集开始，验证无交易股票，并用全部活跃股票建立分组时钟。
先计算当日全体 211 列，再打开参考分区核对键和每个值。单侧空值、正负零和类型差异也判为失败。
结果见 `compared_YYYYMMDD.tsv`、`inputs_YYYYMMDD.tsv` 和 `summary_YYYYMMDD.json`。
若参考数据刚被替换，须核对 `reference_sha256` 并重新复算。

12 月 18 日旧版导出缺整段午休，延伸至 15:29 以后。下面是历史校准复核，
只可单日使用，09:27 的参数来自已有样本。不得外推到下一交易日。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_wind_clock.py `
    --raw-root $raw --workers 8 --report-dir temp/wind_replay `
    --session 20261218 D:/BaiduNetdiskDownload/20261218 `
    --legacy-gap-ms 16100 18250 --legacy-gap-minute 27
```

### 按需构建独立副本

日常入口增加 `--wind-clock-root`，自动启用 v2 分组，要求独立输出目录。
下面命令会写入指定的副本目录。合并使用本地已有的 L1，不能据此认定 329 列均已独立复现。
同一参数不接受旧版导出或手工缺帧参数。抽样用 `--symbols` 时仍保留全市场 TDX 分组。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/build_l2_daily.py `
    --date 20261225 --raw-root $raw --wind-clock-root $wind `
    --output-dir temp/tdx_wind_shadow --audit-dir temp/tdx_wind_audit --workers 8
```

只有盘前、09:26 至 09:30 前、11:30:04 至 13:00 前和收盘首拍之后的静态窗口允许调整。
若有成交、逐笔恢复行或因子使用的盘口发生变化，就保留原窗口。不能删掉前后状态不同的首条更新，
也不能从未来状态向前补帧。收盘成交本身保留，盘后重复行的增量为零。原始文件始终不动。
`wind_clock` 记录四个窗口增删时刻的合计数和其中未采样的实报条数。
`unresolved_ticks` 是最终时刻集合与目标时刻集合的对称差，和因子值差异分别统计。
`tdx_sha256`、`wind_sha256` 和 `clock_sha256` 分别对应分组时钟、目标时钟和最终时钟，
只校验时刻。旧版的目标时钟含重建与校准。逐股摘要对午夜起毫秒的有符号小端 64 位数组计算，
汇总按股票代码排序后对每行 `代码<TAB>摘要<LF>` 计算 SHA-256。

### 只用通达信推断静态重复帧

`audit_tdx_static.py` 用全市场 v2 IMG 和 TCK 推断采样时刻。按日期递增处理，只使用所列日期中
截至当日的记录。不读取 Wind，不自动补查其他交易日。当天的两组结果都算完后才读取本地参考分区。
只写核对表，不写因子分区。

```powershell
$env:PYTHONPATH = 'tools/ashare_daily;.'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$raw = 'data/ashare_l2_tdx_v2_20261229'
$days = '20261218','20261221','20261222','20261223','20261224','20261225'
& .venv/Scripts/python.exe tools/ashare_daily/audit_tdx_static.py `
    --raw-root $raw --days $days --workers 8 --output temp/tdx_static_audit
```

- 默认范围为候选股票。`stocks` 是当日全市场数量，`evaluated` 才是重算数量。
  `fields_*.tsv` 和 `symbols_*.tsv` 中的 `before`、`after` 只统计重算范围。
  `fixed` 和 `introduced` 分别统计改对和改错的单元格。候选为零时当日未做调整。
  要查看全市场绝对差异，追加 `--full`。新增错误或调整后类型不符返回 1，退出码 0 也可能有残余差异。
- `summary_*.json` 保存参考摘要、参与日期、候选数、午休边界和竞价后缺拍区间。
  竞价后区间为相对 09:27 的毫秒半开区间。午休区间是缺拍窗口**起点**的最小、最大估值。
  只在确认无逐笔事件且盘口不变时改变重复次数，保留实报、逐笔恢复行及收盘成交。
- 独立试算合并表可用 `build_l2_daily.py --date 20261225 --raw-root $raw --tdx-static-clock
  --tdx-prior-days 20261218 20261221 20261222 20261223 20261224 --output-dir temp/tdx_trial`。
  该命令合并已有 L1，要求独立输出路径。历史参数可省略，省略时依赖历史的判断停用。
  与 `--wind-clock-root`、`--auction-gap-ms` 互斥。手工时钟参数只用于独立对照。

详见[纯通达信六日配对和独立日期复核](../../docs/l1_l2_20261230/tdx_static/README.md)。

### 通达信静态重复帧权重试算

`--tdx-static-weights` 在复核工具中显式选择日更采用的加权算法。命令沿用上节环境和交易日。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_tdx_static.py `
    --raw-root $raw --days $days --workers 8 --tdx-static-weights `
    --output temp/tdx_weight_check
```

本模式以原 `--tdx-static-clock` 结果为基准。默认只重算两版提案不同的股票，
`plan.paired_candidates` 表示候选差集大小，`changed_symbols` 表示时钟实际变化的股票数。
如需全量绝对差异，追加 `--full`。两版都从同一份分组快照独立生成。所有结果算好后才打开参考。

只复核 25 日全市场时，使用 `--tdx-prior-days` 单独指定较早的通达信时钟样本。
这些日期必须严格递增且早于核验日，不读取它们的因子参考。沿用上节的环境变量和 `$raw`。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_tdx_static.py `
    --raw-root $raw --tdx-prior-days 20261218 20261221 20261222 20261223 20261224 `
    --days 20261225 --workers 8 --tdx-static-weights --full `
    --output temp/tdx_weight_full_20261225
```

全量报告中 `cells` 为核验单元格数，`exact` 为数值、缺失、零符号、类型均相同的列数，
`clock_sha256` 汇总各股的最终采样时刻。候选回放不报告全市场指标。
权重模式使用竞价后缺口、午休两端和收盘时刻证据，仅调整同股静态重复行的统计次数。
见[25 日全市场验证与七天 35 列对照](../../docs/l1_l2_20261230/tdx_terminal/README.md)。

合并表构建也可将上节的 `--tdx-static-clock` 换成 `--tdx-static-weights`，沿用相同的历史参数和独立输出限制。
统计副本允许给确认静止的原生重复帧零权重，`reported_removed` 包含这些帧，原始 IMG、TCK 均不改。
普通静态时钟保留实报。权重方案在已有日期上校准过，不能从旧版修正数推断后续日期的效果。
上一版的[逐日计数与重点列影响](../../docs/l1_l2_20261230/tdx_weights/README.md)保留供比较。

### 静态时刻对照实验

`audit_l2_clock_effect.py` 仅供归因。先用通达信 v2 独立计算，再在副本上对静态盘口使用 Wind
采样时刻。Wind 只读标的、日期及时间。实验不回写因子，也不改变通达信实报或日更逻辑。
默认需要有午休时刻的完整 Wind 导出。样本文件每行一个后缀式股票代码，省略时检查全体 TCK 股票和参考股票集合。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_l2_clock_effect.py `
    --day 20261224 --raw-root data/ashare_l2_tdx_v2_20261229 `
    --wind-root D:/BaiduNetdiskDownload/20261224/20261224 `
    --workers 4 --report temp/clock_effect_20261224.tsv
```

只有缺午休且延伸至 15:01:30 之后的旧导出才允许下面的诊断参数。18 日的缺帧区间和分钟来自历史校准，
不能直接沿用到其他日期。偏移量从通达信逐笔取得，缺少偏移时中止。只有静态盘口完全不变时才允许改变采样。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_l2_clock_effect.py `
    --day 20261218 --raw-root data/ashare_l2_tdx_v2_20261229 `
    --wind-root D:/BaiduNetdiskDownload/20261218 `
    --legacy-gap-ms 16100 18250 --legacy-gap-minute 27 `
    --workers 8 --report temp/clock_effect_20261218.tsv
```

`tdx_diff` 和 `trial_diff` 分别统计两种输入与参考的差异值，`introduced` 统计实验新增的差异。
`unresolved_ticks` 统计对照后依然不同的时刻数。任一组因子有差异时返回 1。实验结果不计入单源验收。

### 纯通达信午休试算与沪市盘后缺帧检验

沿用六日 `$days` 和 `$raw`。时钟清单来自同批原始文件的 `audit_tdx_only.py --shared-tdx-clock`。
午休脚本只从清单读输入身份、时钟和摘要，重读沪市原报并逐通道排除。盘后脚本先固定全部候选和因子，
才查看 Wind 时刻和参考值。可去掉 `--controls-root` 跳过 B 股对照和相应采集。
两个脚本的退出码 0 表示完成诊断，差异数见各自的 `fields.tsv`。

```powershell
$inputs = '../eltdx/out/tdx-v2/week/tdx'
& .venv/Scripts/python.exe tools/ashare_daily/audit_midday_window.py --raw-root $raw `
    --inputs-dir $inputs --days @days --workers 4 --output temp/qm15_midday
& tools/ashare_collector/target/release/ashare-collector.exe l2 --date 20261221 `
    --codes '900947.SH,900936.SH,900922.SH' --out-root temp/qm15_controls `
    --kinds tck,img --workers 2 --timeout-ms 8000 --retries 1
& .venv/Scripts/python.exe tools/ashare_daily/audit_sh_clock_gaps.py --raw-root $raw `
    --inputs-dir $inputs --days @days --wind-root D:/BaiduNetdiskDownload `
    --controls-root temp/qm15_controls --output temp/qm15_gap
& .venv/Scripts/python.exe tools/ashare_daily/summarize_board_clock_trials.py `
    --baseline docs/l1_l2_factors六日329列差异_20261230.tsv `
    --sources docs/l1_l2_factors六日来源复核_20261230.tsv `
    --boards temp/qm15_final/factors.tsv --midday temp/qm15_midday --output temp/qm15_combined
```

汇总时按股票日与列核对午休增减，保留 `add` 和无实报的 `closing`，排除两种删帧对照和盘后试验。
只替换已复算的十个概念字段和已配对的午休计数，其他值沿用同版本全表基线。
文件摘要、字段覆盖、基线差异或修正计数不一致时终止。两份 329 列试算互相独立，不能累加。

### 34 个板块和四组独立时钟试验

沿用上文的 `$styleArgs`、`$raw`、`$allDays`、`$days`、`$inputs` 和 `temp/qm15_midday`。
本轮还会读取通达信 `T0002/hq_cache/gbbq`、`profile.dat`、上市日参考价及最近九个交易日的涨跌停记录。
仅使用 `--listings` 可单验次新组，`--activity` 加入换手、强势和异动组。
`--issue` 与 `--recent-limits` 分别引入调整后的发行价、近期涨跌停事件。
不传 `--infer-changes` 和 `--triples` 时仅按规则估算，不从板块行情反推少数成员。

```powershell
$trial = @('--extremes','--vintages','--listings','--activity','--issue',
    '--recent-limits','--infer-changes','--triples')
& .venv/Scripts/python.exe tools/ashare_daily/audit_movement_boards.py @styleArgs @trial `
    --days @allDays --close-only --output temp/qm20_closes
& .venv/Scripts/python.exe tools/ashare_daily/audit_movement_boards.py @styleArgs @trial `
    --days @days --raw-root $raw --workers 5 --output temp/qm20_delta
# 配对表仍有差异时返回 1。确认六日 factors.tsv 齐全再汇总。
$timing = @('--raw-root',$raw,'--inputs-dir',$inputs,'--workers','3','--days') + $days
& .venv/Scripts/python.exe tools/ashare_daily/audit_midday_1253.py @timing --output temp/qm16_1253
& .venv/Scripts/python.exe tools/ashare_daily/audit_midday_edges.py @timing --output temp/qm17_edges
& .venv/Scripts/python.exe tools/ashare_daily/audit_wait_stability.py @timing `
    --replay --wind-root D:/BaiduNetdiskDownload --output temp/qm19_wait
& .venv/Scripts/python.exe tools/ashare_daily/summarize_board_clock_trials.py `
    --baseline docs/l1_l2_factors六日329列差异_20261230.tsv `
    --sources docs/l1_l2_factors六日来源复核_20261230.tsv `
    --boards temp/qm20_delta/factors.tsv --report-clocks `
    --clocks temp/qm15_midday temp/qm16_1253 temp/qm17_edges temp/qm19_wait `
    --output temp/qm20_combined
```

等待段的 `--wind-root` 可省略。指定时仅在全部候选计算后核对等待段时刻。
组合报告要求各试验按股票和日期无交集，即使是剔除的对照也不能重复。实报删帧不进入报告。
`clocks_only.tsv` 保持原 L1，`all_local.tsv` 固定本地名单刷新 34 组，
`vs_local.tsv` 还包括整表选取和较晚文件的回推。详见[逐列回放与限制](../../docs/l1_l2_20261230/extension/README.md)。

### 45 个板块、历史时钟及 12:53 同组冲突

沿用上节的参数。以下全部为诊断，不写因子分区。早期日线采集只在本地缺文件时连接行情服务。
先用 2016 年以来的通达信日线和除权事件筛选可能创纪录的股票，再为其中较早上市的股票补齐历史。
2009 至 2015 年取本地 Tushare 日线，2009 年以前从通达信补查最高价、最低价。
`--extended` 加周度活跃与估值组，`--early-bars` 加断板、融资和历史极值。
`--retrospective-state` 明确允许国企标签回溯，同时检验近期弱势初筛与板块行情修正。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/collect_record_history.py `
    --days @allDays --tdx-root D:/softwore/tdx --tushare D:/tushare-data `
    --output temp/qm21_early
$extra = @('--extended','--early-bars','temp/qm21_early','--retrospective-state')
& .venv/Scripts/python.exe tools/ashare_daily/audit_movement_boards.py @styleArgs @trial @extra `
    --days @allDays --close-only --output temp/qm23_closes
& .venv/Scripts/python.exe tools/ashare_daily/audit_movement_boards.py @styleArgs @trial @extra `
    --days @days --raw-root $raw --workers 8 --output temp/qm23_delta
# 逐值差异非零时返回 1。核对 factors.tsv 覆盖六日后再继续。
& .venv/Scripts/python.exe tools/ashare_daily/audit_midday_history.py @timing `
    --output temp/qm21_history
& .venv/Scripts/python.exe tools/ashare_daily/audit_wait_history.py @timing `
    --replay --wind-root D:/BaiduNetdiskDownload --output temp/qm21_wait_history
& .venv/Scripts/python.exe tools/ashare_daily/summarize_board_clock_trials.py `
    --baseline docs/l1_l2_factors六日329列差异_20261230.tsv `
    --sources docs/l1_l2_factors六日来源复核_20261230.tsv `
    --boards temp/qm23_delta/factors.tsv --report-clocks `
    --clocks temp/qm15_midday temp/qm16_1253 temp/qm17_edges temp/qm19_wait `
        temp/qm21_history temp/qm21_wait_history --output temp/qm23_combined
& .venv/Scripts/python.exe tools/ashare_daily/audit_lunch_identifiability.py `
    --raw-root $raw --inputs-dir $inputs --wind-root D:/BaiduNetdiskDownload `
    --days 20261221 20261222 20261223 20261224 20261225 --workers 3 `
    --offset-ms 1194 --output temp/qm23_conflict
```

最后一项对相位 0、偏移 1194 毫秒的深市全组分别计算保留和跳过 12:53 的 211 列。
完成两组计算后才读取参考值和 Wind 时刻。结果不参与汇总或日更。
见[时钟证据与 329 列逐值复核](../../docs/l1_l2_20261230/history/README.md)。

### 少量时刻校准实验

先用 `audit_tdx_only.py --shared-tdx-clock` 得到当日时钟清单。
`audit_auction_effect.py` 仅读取清单的时钟和身份字段，按相位抽取当日 Wind 样本。
默认只测 09:27 附近。加 `--idle` 另测盘前、12:53、12:55 和收盘终拍。
Wind 目录格式为 `根目录/日期/日期/后缀式股票代码/行情.csv`。只适用于带完整午休的导出。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_auction_effect.py `
    --raw-root data/ashare_l2_tdx_v2_20261229 `
    --inputs-dir ../eltdx/out/tdx-v2/week/tdx --wind-root D:/BaiduNetdiskDownload `
    --days 20261221 20261222 20261223 20261224 20261225 --output temp/clock_sample `
    --workers 8 --idle --baseline docs/l1_l2_factors六日329列差异_20261230.tsv
```

`auction_*` 和 `combined_*` 分别记录竞价和联合实验的股票与逐列差异，`anchor` 标记参与
时钟推断的股票。`--baseline` 只在复算结束后汇总未变动的股票，必须使用同一版本独立计算的
基线。输出 `clock_fields.tsv` 的 `combined` 列为联合实验的剩余不同值数。
退出码 0 仅表示诊断完成。每种试验都保留原生实报输入和独立结果，调整只发生在实验副本。

### 深市午休切点的可分辨范围

以下命令只使用时钟清单中的时间、标识和文件摘要。逐只核对 IMG 和 TCK 原始文件，
用连续竞价期间的累计成交量及买卖委托总量确定能产生相同逐笔切点的完整毫秒区间，
再从 Wind 读取 12:53 是否存在。报告的 `first_ms`、`last_ms` 均包含端点，
`before_errors` 和 `after_errors` 是紧邻区间外的错误快照数。
退出码 0 代表时钟区间可核验，不代表因子无差异。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/audit_tdx_phase_resolution.py `
    --days 20261221 20261222 20261223 20261224 20261225 --offset-ms 1194 `
    --raw-root data/ashare_l2_tdx_v2_20261229 --inputs-dir ../eltdx/out/tdx-v2/week/tdx `
    --wind-root D:/BaiduNetdiskDownload --report temp/tdx_phase.tsv
```

### 通达信日更与历史时钟缓存

日更由 `run_daily.py` 调用 `build_l2_daily.py`。不指定输出目录时，两者默认用通达信 v2 IMG 和 TCK、
同日分组时钟和自动静态权重。常规命令无需额外时钟开关。以下命令中 `$day` 为要更新的八位交易日。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/run_daily.py `
    --date $day --collect --workers 8 --collect-workers 12 --audit-dir temp/daily_audit
```

已经采集原始文件时省略 `--collect`。默认原料目录是数据湖同级的 `ashare_l2_raw`，
采集、计算和检查使用同一路径。使用自定义目录时传 `--raw-root`。
日更在全市场核对通过后，将当天的时刻观测压缩保存到原料目录内的
`_tdx_clock_v1/YYYYMMDD.parquet`，其中没有因子值、委托和完整盘口。
每日只读取严格早于目标日、最近至多五份缓存。历史不足时使用现有样本，
无历史时只执行当日可判断的规则。已选缓存损坏时停止并报错。
常规原料清理仅遍历 `dt=*`，不会删除这些小文件。

在另一台机器部署或补充历史时，可从已有 v2 全市场归档建立缓存。该步骤只读取
当日 L1 股票、日期和成交量用于核验覆盖，不生成因子，正常日更无需重复。

```powershell
& .venv/Scripts/python.exe tools/ashare_daily/warm_tdx_history.py `
    --raw-root data/ashare_l2_tdx_v2_20261229 --cache-root data/ashare_l2_raw `
    --days 20261218 20261221 20261222 20261223 20261224 20261225 --workers 8
```

已有合并分区先检查列结构、日期和股票键，符合要求就跳过，不重写数据和来源文件。
即使存在过期的自建来源记录，也不会覆盖官方替换文件。已有文件异常时保留原件并报错。
新分区写入前先完成全部计算。若计算期间目标路径被其它任务占用，停止发布。
只有带自建标记的 L1 才用当日逐笔净额刷新行业及概念排名，下载的 L1 作为只读输入。
在 `run_manifest.json` 和 `provenance.json` 中查看 `tdx_static_clock` 的模式、历史日期和调整行数。

### 发布范围

正式 L2 只用通达信，合并表中的其他列仍由当日 L1 提供。日更使用 L1 代码清单检查原始文件覆盖。
只有缺逐笔时同源快照覆盖开盘前至收盘、累计量额和笔数为零且 L1 成交量也为零，
才允许按无成交单列。其余缺文件、解码失败、空输入和计算错误均会中止本次 L2 发布。
若唯一问题类型为收盘后同一秒内的毫秒回退，须能核实整秒重置与后续确认帧，
并要求 v2 全段累计量额、笔数、开高低和盘口量为零，累计及档位有效位完好。
跨秒倒序、盘中倒序、丢包或字段异常均不放行。
输出元数据的 `l2_source` 为 `tdx`。

抽样、手动设置竞价缺口请使用 `build_l2_daily.py --output-dir <独立目录>`。
Wind 和混合实验命令也必须显式指定独立目录，禁止写入正式 `6_ml_datasets/l1_l2_factors`。
日更不启用这些选项，也不会在缺失时改用其他来源。

## 目录

```
tools/ashare_daily/
  README.md
  collect_l2.py                 # 封装 Rust 采集器：构造股票池 + 调用 ashare-collector
  build_daily.py                # P1 L1 日更流水线（index/复权/技术/情绪/估值/features/l1）
  build_l2_daily.py             # L1 + 原始 L2(.tck/.img) -> l1_l2_factors（329 列）
  audit_tdx_only.py             # 只读 TDX 独立回放，可选事后逐值复核
  build_l2_wind.py              # Wind 对照实验，需指定独立输出目录
  audit_l1_l2.py                # 内存重算并逐值核对，仅读取原始数据和对照分区
  build_l2_elths.py             # 混合对照实验，需指定独立输出目录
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

# 3) 全市场 L2 原始采集（优先当天 L1，无 L1 时使用已有日线股票池）
python tools/ashare_daily/collect_l2.py --date 20261221 --workers 12

# 4) 单独生成 L1 数据集
python tools/ashare_daily/build_daily.py --date 20261221

# 5) L1 + L2 合并生成 l1_l2_factors（329 列）
python tools/ashare_daily/build_l2_daily.py --date 20261221 --workers 8

# 5b) 有 Wind L2 原始目录（每标的 行情.csv/逐笔成交.csv/逐笔委托.csv）时的独立对照实验
python tools/ashare_daily/build_l2_wind.py --date 20261218 \
  --wind-root D:/BaiduNetdiskDownload/20261218 --workers 12 \
  --output-dir temp/shadow_wind_20261218_v5

# 5c) 只读复核。检测到不一致或类型不同返回 1，--report 只写逐列统计
python tools/ashare_daily/audit_l1_l2.py --dates 20261218 --workers 8 --report temp/img.tsv
python tools/ashare_daily/audit_l1_l2.py --dates 20261218 --wind-root D:/BaiduNetdiskDownload/20261218 --report temp/wind.tsv
# 缺少原始逐笔时只能核对 L1 到合并表的映射
python tools/ashare_daily/audit_l1_l2.py --dates 20261207,20261208 --merge-only

# 6) 端到端日更（--collect 在 L1 之后采集全市场 L2）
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
正负零数值相等，逐列报告另用 `signed_zero_diff` 记录符号差异，便于核对二进制摘要。
复核工具拒绝带自建标记的参考分区。若旧 `provenance.json` 与当前文件的 SHA-256
不同，会提示核实替换来源。复核口径和跨日结果见[12 月 7 至 25 日复核](../../docs/l1_l2_factors跨日复核_20261228.md)。
使用 `--symbols-file` 可以逐日核对同一组 L2 标的，每行一个后缀式代码。L1 仍核对全天。

日更保留原生报价，静态权重只作用于计算副本。历史回放若已确认当日少一条静态重复报价，
`audit_l1_l2.py`、`build_l2_daily.py` 和 `build_l2_wind.py` 可显式传入
`--auction-gap-ms START END`，区间为一分钟内的毫秒数，左闭右开。
只对指定的一个交易日生效。12 月 18 日旧版 Wind 的实验参数为
`--auction-gap-ms 16100 18250 --wind-gap-minute 27`。后一个参数仅供
`audit_l1_l2.py --wind-root` 指定历史重复帧所在分钟，范围 26 至 29。
样本无法唯一确定缺失分钟，不应把旧值写入日更任务。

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
偏度与峰度优先使用 Windows SDK 10.0.22621.0 所附 x64 UCRT 10.0.22621.5040 的标量幂函数。
仅使用本机已安装、文件 SHA-256 相同、FMA3 已启用的版本。程序不会更改 FMA3 开关。
不可用时先尝试系统目录的 VC++ 2013 `msvcr120.dll`，再回退到系统数学库和 NumPy。
全表报告和通达信核验摘要的 `power_runtime` 记录实际选择。缺少 SciPy 时拟合回退到 NumPy。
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
- P3：211 列 L2 因子引擎已实现；公式来源已定位到归档 `scripts/l2_alpha300_factors.zip`（12 个模块）并接入 `l2_ref/`，与官方 20261218 全市场逐列对照（详见进展文档）；`.img` 路径推算午休和盘后快照，保留 SZ `U` 委托类型。混合对照仅用于独立实验。
- P4：影子对比、provenance/manifest、健康检查与切换 runbook 已提供，待连续影子运行后选定 T0。
