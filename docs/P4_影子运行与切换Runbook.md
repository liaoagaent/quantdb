# P4 影子运行、切换与运维 Runbook

> 更新时间：2026-12-22
> 适用：A 股自建日更管线（`tools/ashare_daily/`）

## 1. 影子生产流程（T0 之前）

每个交易日收盘后，在 `daily_unadjusted` 目标日分区就绪后执行：

```powershell
# 1) 采原始 L2（全市场，Rust；可中断续跑，默认跳过已完成文件）
.venv\Scripts\python.exe tools\ashare_daily\collect_l2.py --date 20261222 --workers 12

# 2) 端到端生成 L1 + L1/L2 合并 + provenance/manifest
#    若上一步已采完可去掉 --collect
.venv\Scripts\python.exe tools\ashare_daily\run_daily.py --date 20261222 --workers 8 `
  --audit-dir temp\audit

# 3) 健康检查（失败返回非 0，可接监控告警）
.venv\Scripts\python.exe tools\ashare_daily\check_daily.py --date 20261222

# 4) 官方周更到达后做重叠日影子对比（示例）
.venv\Scripts\python.exe tools\ashare_daily\build_l2_daily.py --date 20261218 `
  --symbols 600519.SH,000001.SZ --workers 2 --output-dir temp\shadow_20261218
.venv\Scripts\python.exe tools\ashare_daily\validate_daily.py --date 20261218 `
  --dataset l1_l2_factors --generated temp\shadow_20261218\dt=20261218\data.parquet `
  --out-json temp\shadow_20261218.json --out-md temp\shadow_20261218.md
```

建议节奏：
- 每日盘后 17:00 后触发一次采集（Rust 全市场约 15~20 分钟，视并发/超时重试而定）；22:00 再跑一次补漏；
- 每日生成 8 个 L1 分区 + `l1_l2_factors`（329 列）；`check_daily.py` 检查覆盖率、行数、NaN、schema；
- 每周官方更新后逐列记录 `validate_daily.py` 报告，观察 ≥2 周；
- 原始 L2 staging 默认保留 7 天：`cleanup_staging.py --keep-days 7`（无 `--delete` 为演练）。

### 验收门限（建议）

| 层级 | 门限 |
|---|---|
| 行/标的覆盖 | `l1_factors` 与官方当日/最近交易日同数量级（≥5,000）；`l1_l2_factors` 覆盖原始采集成功标的 ≥99% |
| schema | 列数/列序/dtype 与官方分区完全一致（119 / 329 列） |
| L1 核心 | 行数一致；公式已对齐列相对误差≤1e-6；高相关列 Pearson≥0.99 |
| L2 核心 | 已校准列（资金流/委托撤单/成交结构/时段）逐值一致或≥99% 标的相对误差≤1e-4；其余列 Pearson≥0.8 占比≥70% |
| 稳定性 | 连续 5 个交易日无人工干预，`check_daily.py` 全绿 |
| 下游 | 训练/推理/回测可读取自建分区，无 schema 报错 |

## 2. 切换设计（T0+1）

- 官方历史分区（`dt <= T0`）保持只读不改。
- 自建从 `T0+1` 开始直接写入 `data/quantdb/<dataset>/dt=YYYYMMDD/`（新日期），因此下游按最新 `dt` 读取时自然切换。
- 官方周更若覆盖了自建日期，需确保同步脚本跳过第 6 类 ML 分区或保留自建分区（`sync_quantdb` 对自建日期加保护/仅同步非第 6 类）。
- 缺口/漏采：
  - 日线/估值/技术/情绪/features/L1：可用 `daily_unadjusted` + 基础表重算补齐；
  - L2：eltdx hishf `.tck/.img` 可回补历史（实测 2020-12 起）；按 `collect_l2.py --date <漏采日>` 补采后再 `build_l2_daily.py`。
- 选择 `T0` 依据：影子对比连续 2 周通过、监控无异常、上游日线/财务补数链路稳定。

## 3. 下游刷新清单

1. **Qlib cache**：按项目现有 QuantDB→Qlib 流程重建/增量刷新（`backend/services/engine/qlib_data_builder.py` 等），确认新增日期进入行情/因子缓存。
2. **PG `stock_daily_latest`**：执行
   ```bash
   python scripts/data/maintenance/sync_stock_daily_latest_from_parquet.py
   ```
3. **容器服务**：自建分区写完后按需刷新 DuckDB 视图/重启读取方：
   ```bash
   docker compose restart quantmind celery-worker celery-beat
   ```
4. **训练/推理**：训练前确保自动同步不覆盖自建 `dt` 分区；模型元数据记录 `factor_spec_sha256`（provenance.json）与数据版本。

## 4. 监控与告警

- 调度入口：Windows 任务计划 / Linux cron 调用 `run_daily.py --date $(date +%Y%m%d) --collect`；
- 失败处理：`check_daily.py` 非 0 退出 → 告警；`data/ashare_l2_raw/dt=.../summary.json` 查看失败标的；重跑 `collect_l2.py` 幂等补漏（跳过已有文件）；
- 关键指标：`cover_tck/img`、`l1_l2_factors` 行数、NaN 比例、与上一日行数跌幅、耗时、失败股票数。

## 5. 回滚预案

- 自建新日期出现严重问题时：
  1. 暂停当日自建调度任务；
  2. 将故障日期之后的官方分区重新同步回 `data/quantdb`（以官方周更最新为准），或临时将下游读取切到官方截止日 `T0`；
  3. 回退模型至使用 `T0` 版本因子的最新 checkpoint（模型元数据保留 feature/factor_spec 版本）；
  4. 保留 `provenance.json` / `run_manifest.json` 与 staging 失败日志用于复盘。
- 不删除官方历史分区；自建分区可单独删除重建。

## 6. 当前状态

- 2026-12-18 样本影子对比：5 股 `l1_l2_factors`，327 列中 match 188 / medium 84 / low 55（详见 `docs/P3_L2因子引擎进展.md`）。
- 2026-12-21 全市场自建：`daily_forward/backward`、`valuation`、`technical_indicators`、`market_sentiment`、`features_daily`、`l1_factors` 以及全市场 `l1_l2_factors`（见 `docs/P2_全市场采集实测.md`）。
- 待完成：连续 2 周每日自动运行 + 官方周更对比 → 确定 T0。
