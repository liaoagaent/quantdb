# 2026-12-30 当天 L2 采集与核对

本次核验单独保留通达信 7719、通达信盘后高频、同花顺 8901 和 Wind 四组输入。
所有审计脚本只写对照报告。日更仍使用通达信盘后文件与历史时钟，Wind 和同花顺不参与日更。

## 统计范围

从当日未复权日线固定 5,585 只股票，其中沪市 2,319 只、深市 2,906 只、北交所 360 只。
当天 L1 覆盖沪深 5,225 只。用日线成交量区分 5,217 只有成交股票与 8 只停牌股票。
北交所单列，不计入沪深 L2 的 211 列逐值验收。Wind 包中额外的非本池证券不参与计算。

本地清单及核验结果保存在 `data/l2_compare/20261230`，实际采集目录以各自的 `dt=20261230` 分区为准。
一次运行的汇总只反映那批请求。应合并各次清单，并核对文件是否存在、是否能解码、是否为当天标的。

| 来源 | 输入 | 检查与限制 |
|---|---|---|
| 通达信 7719 | `tdx7719` | 登录后分页取逐笔，按股校验成交、委托最终游标。时间精确到秒，原始记录没有日期，需与带日期的来源核对。 |
| 通达信 Hishf | `data/ashare_l2_raw` | TCK 保留毫秒逐笔，IMG v2 保留十档股数及有效性。逐股校验文件头，缺失 TCK 时另查是否停牌。 |
| 同花顺 8901 | `ths` | 7169 成交，7175 委托，7170、7171 买卖撤单，4096 十档。HD1 原始响应无损压缩，保留字段、重复时刻和校验摘要。 |
| Wind | `D:/BaiduNetdiskDownload/20261230/20261230` | 独立读取行情、逐笔成交与逐笔委托三张 CSV，校验股票代码与日期。 |

## 采集

以下命令在 QuantMind 项目根目录执行。当天逐笔接口有保存时限，跨日只能复核已有归档。
已有 `universe.csv` 时跳过 `--prepare`，避免重写当初的股票池。

```powershell
$env:PYTHONPATH = 'tools/ashare_daily;.;../eltdx/src;../elths/src'
$day = '20261230'
$base = "data/l2_compare/$day"
$wind = "D:/BaiduNetdiskDownload/$day/$day"
$daily = 'tools/ashare_daily'
python "$daily/audit_today_coverage.py" --date $day --prepare
python "$daily/collect_l2.py" --date $day --codes-file "$base/all.txt" --workers 12
python "$daily/capture_today_tdx.py" --date $day --out-root "$base/tdx7719" --credentials D:/l2capture --codes-file "$base/hs.txt" --workers 1 --batch 8
python "$daily/capture_today_ths.py" --date $day --out-root "$base/ths" --symbols-file "$base/all.txt" --workers 5 --rps 12
python "$daily/capture_today_ths.py" --date $day --out-root "$base/ths" --symbols-file "$base/all.txt" --after-hours --workers 3 --rps 10
```

- 7719 使用一个可复用会话。并发登录出现断连，较大的批次也出现过无响应。登录故障与 Hishf 的可用性分开记录。登录文件不进仓库。
- 同花顺对沪市风险警示股使用市场 22，普通沪股使用 17。首次运行中，按当天 `market_codes(22)` 的代码表另查 79 只，其中 77 只取得五类响应，2 只停牌。脚本现在遇到沪市 17 空响应会再查 22，亦可传当日 `--market22-file` 直接路由。
- 同花顺默认查询 09:15:00 至 15:05:00。用 `--after-hours` 单独保存 15:05:01 至 16:05:00 的响应。空响应可能源于无事件、停牌或上游缺失，不能直接计为覆盖。两段共同用于盘后核对，因子计算保留原有截止规则。

## 离线核验

```powershell
python "$daily/audit_today_coverage.py" --date $day --wind-dir $wind
python "$daily/audit_today_events.py" --date $day --workers 3 --output-dir "$base/event_audits"
python "$daily/audit_today_7719.py" --date $day --workers 3 --output-dir "$base/audit7719"
python "$daily/audit_today_depth.py" --date $day --workers 4 --wind-dir $wind --output-dir "$base/depth_audits"
python "$daily/audit_today_factors.py" --date $day --workers 5 --wind-root $wind --output-dir "$base/factor_audits" --event-check --diagnostic
```

每次执行生成独立时间戳目录，保留缺失明细。原始流、时点与因子分别判定。

1. 原始逐笔按同股同类事件的可比编号匹配，保留单侧、重复编号和无效编号。7719 不带 TCK 的成交序号，使用买卖委托号对并单列原始序列。深市撤单原价与按原委托号回查的价格分别统计。每秒内的具体毫秒顺序无法由秒级接口验证。
2. 十档比较范围为 09:15:00 至 15:01:30，使用原始时刻和同一时刻出现序号配对。逐档比较 40 个价量字段。两源共同缺少的 Wind 时刻是原始覆盖缺口。时点并集仅代表理论可补上限，不会回填生产数据。
3. 先在完整沪深股票池上生成通达信当日时钟方案，使用此前最多五个交易日的通达信缓存。Wind 三表另行计算 211 列。逐值比较不取整、不设误差容限，检查单侧空值、符号零和类型。另在独立副本上仅替换静态时刻，统计消除和新增的差异。
4. 参照值是用同一套因子代码从 Wind 原始行情独立重算的结果。官方当日合并表发布后仍需另验 329 列。共同原始字段相等不代表未返回字段相等，也不能由单日结果外推后续交易日。
