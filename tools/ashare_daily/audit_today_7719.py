"""Read-only audit of completed eltdx 7719, historical TCK and elths HD1 files."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audit_today_events as ev  # noqa: E402
import capture_today_tdx as live  # noqa: E402

POST = "post_trade"
GUIDE = """离线沪深 7719 逐股核验。stocks.tsv 包含日线量、股票状态、逐源摘要和完整性，gaps.tsv 标明未覆盖流。
匹配只看 matches.tsv 的实际两源可读部分。by_market.tsv 按市场、对照源和事件类型加总，不把缺流当成零行。
7719 日期是上海本地请求日，服务端未返回交易日。校验归档 SHA256、行数和尾游标，不能独立证明当日和全市场完整性。
7719 time_seconds 从 06:00 起，价格核验 price_raw / 10000，股数为 volume * 100 + odd_lot_shares。
TCK 毫秒向下取整到自然秒，HD1 为 Unix 秒。未比较毫秒、通道、成交主动方向或逐笔间隔。
7719 没有成交序号。成交按正且唯一的买卖委托号对配对，不用 TCK seq 或 HD1 dt1 填补。重复、无效编号分别列出。
7719 15:00:00 之后的成交与 TCK P 单列。HD1 7169 仅比较 15:00:00 及之前的成交，不计入盘后逐笔配对。
原始委托按 order_id 对沪市 TCK 非零买卖委托号、深市 TCK seq 和 HD1 7175 dt1。7719 action B/S 与方向核对。
委托类型仅与 TCK order_type_or_side 核对。撤单按 action C、side B/S 分流，以原委托号对 TCK C、HD1 7170/7171 dt37。
撤单秒取 HD1 dt82，dt56 是原委托时刻。深市 TCK 撤单原价常为 0。original_* 另按唯一原委托回查，不改原始价或 exact。
对 TCK 回查 TCK 原单，核对 7719 撤价及两边撤单秒、股数。对 HD1 回查 7719 原单，同时核对 dt20、dt56。
live 为 7719，other 对应 source 列。second_shares_equal 仅表示配对后秒与股数一致。first_difference 展示首笔已配对但数值不同的记录。
缺 7719 时跳过其余来源的解码，stocks 中 tck_present 与 ths_*_record 只表示清单状态，不构成内容核验。
paired 为同股同流一对一编号数。exact 要求配对且秒、价、股数、可比方向与类型均精确相等，ordered_equal 另查原始行序。
complete_exact 仅限非空两边全量逐值相等。共同空流不是有效证据。只比较可见列，不推断因子一致。
主覆盖统计为沪深四种常规流，含买撤与卖撤分别核验。北交所单列未核验，不能据此推断上游是否支持。
"""


def _pair_key(buy, sell):
    """Encode each pair injectively. No truncation or float joins of packed IDs."""
    valid = (buy > 0) & (sell > 0)
    if np.any((buy > 0xFFFFFFFF) | (sell > 0xFFFFFFFF)):
        raise ValueError("order_id_exceeds_32_bits")
    ids = np.zeros(len(buy), dtype=np.uint64)
    ids[valid] = (buy[valid].astype("u8") << 32) | sell[valid].astype("u8")
    return ids


def _convert(values):
    seconds = values["time_seconds"].astype("i8") + 21600
    if (seconds >= 86400).any() or (seconds < 21600).any():
        raise ValueError("invalid_7719_time")
    if np.any(values["price_raw"] / 10000 != values["price"]):
        raise ValueError("invalid_7719_price_unit")
    odd = values["odd_lot_shares"]
    lots = values["volume"]
    if np.any(odd >= 100) or np.any(lots > (np.iinfo("i8").max - 99) // 100):
        raise ValueError("invalid_7719_quantity")
    return {
        "second": seconds,
        "price": values["price"],
        "shares": lots.astype("i8") * 100 + odd,
    }


def _take(data, mask):
    return {key: values[mask] for key, values in data.items()}


def _streams(trades, orders, out):
    t = _convert(trades)
    t["id"] = _pair_key(trades["buy_order_id"], trades["sell_order_id"])
    post = t["second"] > 54000
    order = _convert(orders)
    order["id"] = orders["order_id"]
    action, side = orders["action"], orders["side"]
    orig = (action == 66) | (action == 83)
    buy = (action == 67) & (side == 66)
    sell = (action == 67) & (side == 83)
    unknown = ~(orig | buy | sell)
    if unknown.any():
        raise ValueError(f"unknown_7719_order_action_or_side={int(unknown.sum())}")
    data = {
        7169: _take(t, ~post),
        POST: _take(t, post),
        7175: _take(order, orig),
        7170: _take(order, buy),
        7171: _take(order, sell),
    }
    data[7175].update(side=np.where(action[orig] == 66, 1, 2), order_type=side[orig])
    for p, rows in data.items():
        out[f"live_{ev.KINDS.get(p, POST)}_count"] = len(rows["id"])
    out["live_post_volume"] = int(data[POST]["shares"].sum())
    ev._volume(out, "live", data[7169]["shares"])
    return data


def _live(folder, day, symbol, out):
    meta = live.existing(folder, day, symbol)
    stamp = datetime.fromisoformat(meta["captured_at"])
    if (
        stamp.tzinfo is None
        or stamp.astimezone(ev.SH_TIME).strftime("%Y%m%d") != day
        or meta["time_origin"] != "06:00:00+08:00"
        or meta["time_unit"] != "seconds"
    ):
        raise ValueError("7719_clock_mismatch")
    streams = []
    for name in live.FIELDS:
        out["live_" + name + "_sha256"] = meta["sha256"][name]
        table = pq.ParquetFile(folder / f"{name}.parquet").read(use_threads=False)
        if any(c.null_count for c in table.columns):
            raise ValueError("null_7719_fields")
        streams.append({k: table[k].to_numpy() for k in table.column_names})
    data = _streams(*streams, out)
    if meta["cancels"] != len(data[7170]["id"]) + len(data[7171]["id"]):
        raise ValueError("7719_cancel_count_mismatch")
    out["live_captured_at"] = meta["captured_at"]
    return data


def _tck(path, out):
    header, x = ev.l2_io.read_colbin(path)
    if (
        not header["record_count"]
        or header["kind"] != "tck"
        or header["symbol"] != out["symbol"]
        or str(header["date"]) != out["date"]
        or header["units"]["volume_shares"] != "shares"
    ):
        raise ValueError("wrong_tck_identity_or_unit")
    data = ev._tdx(x, out["market"], out)
    if out["tdx_cancel_unknown_side"] or not np.isin(x["rec_type"], [0, 1]).all():
        raise ValueError("unclassified_tck_events")
    data[7175]["order_type"] = x["order_type_or_side"][x["rec_type"] == 0]
    data[7169]["id"] = _pair_key(data[7169]["buy_id"], data[7169]["sell_id"])
    mask = (x["rec_type"] == 1) & (x["exec_type_or_side"] == 80)
    ts = x["time_ms"][mask] // 1000
    data[POST] = {
        "id": _pair_key(x["buy_order_id"][mask], x["sell_order_id"][mask]),
        "second": (ts // 10000) * 3600 + (ts // 100 % 100) * 60 + ts % 100,
        "shares": x["volume_shares"][mask],
        "price": x["price"][mask],
    }
    out["tck_sha256"] = live.digest(path)
    return data


def _match(a, b, originals=None):
    i, j, na, nb = ev._join(a["id"], b["id"])
    stats = {"paired": len(i)}
    for key, data, count in (("live", a, na), ("other", b, nb)):
        invalid = int((data["id"] <= 0).sum())
        stats[key] = len(data["id"])
        stats[key + "_invalid"] = invalid
        stats[key + "_duplicate"] = stats[key] - invalid - count
        stats[key + "_unpaired_unique"] = count - len(i)
    equal = np.ones(len(i), dtype=bool)
    ordered = len(i) > 0 and np.array_equal(a["id"], b["id"])
    for k in ("second", "shares", "side", "order_type", "price"):
        if k not in a or k not in b:
            continue
        eq = a[k][i] == b[k][j]
        stats[k + "_equal"] = int(eq.sum())
        equal &= eq
        ordered = ordered and np.array_equal(a[k], b[k])
        if k == "shares":
            stats["second_shares_equal"] = int(equal.sum())
    stats["exact"] = int(equal.sum())
    stats["complete_exact"] = 0 < stats["live"] == stats["other"] == stats["exact"]
    stats["ordered_equal"] = ordered
    if not equal.all():
        p = np.flatnonzero(~equal)[0]
        k, m = i[p], j[p]
        fields = ("second", "shares", "price", "side", "order_type")
        delta = {
            name: [a[name][k].item(), b[name][m].item()]
            for name in fields
            if name in a and name in b and a[name][k] != b[name][m]
        }
        stats["first_difference"] = json.dumps(
            {"key": str(a["id"][k]), "live_row": int(k), "other_row": int(m), **delta}
        )
    if originals is not None:
        # TCK can emit zero-priced cancellations. Keep direct price comparisons.
        k, m, _, _ = ev._join(originals["id"], a["id"][i])
        raw = b["price"][j[m]]
        same = originals["price"][k] == a["price"][i[m]]
        stats.update(
            original_found=len(k),
            original_price_equal=int(same.sum()),
            live_price_zero=int((a["price"][i] == 0).sum()),
            other_price_zero=int((b["price"][j] == 0).sum()),
            price_diff_live_zero=int(
                ((a["price"][i] == 0) & (b["price"][j] != 0)).sum()
            ),
        )
        if "created" in b:
            stamp = originals["second"][k] == b["created"][j[m]]
            stats["original_time_equal"] = int(stamp.sum())
            same &= stamp & (raw == originals["price"][k])
        same &= a["second"][i[m]] == b["second"][j[m]]
        same &= a["shares"][i[m]] == b["shares"][j[m]]
        stats["original_exact"] = int(same.sum())
    return stats


def _one(task):
    day, symbol, volume, active, folder, path, ths, entries = task
    market = ev.StockCodeUtil.exchange(symbol)
    out = {
        "date": day,
        "symbol": symbol,
        "market": market,
        "daily_volume": volume,
        "active": active,
        "tck_present": path is not None,
        **{
            f"ths_{p}_record": entries.get(p, {}).get("status", "missing")
            for p in ev.KINDS
        },
    }
    scores, gaps = [], []

    def gap(source, reason):
        out[source + "_status"] = str(reason)[:180]
        gaps.append(
            {
                "symbol": symbol,
                "market": market,
                "source": source,
                "status": str(reason)[:180],
            }
        )

    def score(source, p, other, orders=None):
        row = _match(data[p], other, orders)
        scores.append(
            dict(
                symbol=symbol,
                market=market,
                source=source,
                kind=ev.KINDS.get(p, POST),
                **row,
            )
        )

    if market not in ("SH", "SZ"):
        gap("market", "not_audited")
        return out, scores, gaps
    if folder is None:
        gap("live", "missing")
        return out, scores, gaps
    try:
        data = _live(folder, day, symbol, out)
        out["live_status"] = "ok"
    except Exception as exc:
        gap("live", exc)
        return out, scores, gaps
    if path is None:
        gap("tck", "missing")
    else:
        try:
            other = _tck(path, out)
            out["tck_status"] = "ok"
        except Exception as exc:
            gap("tck", exc)
        else:
            for p in (*ev.KINDS, POST):
                score("tck", p, other[p], other[7175] if p in (7170, 7171) else None)
            del other
    midnight = int(
        datetime.strptime(day, "%Y%m%d").replace(tzinfo=ev.SH_TIME).timestamp()
    )
    for p in ev.KINDS:
        key = f"ths_{p}"
        item = entries.get(p)
        if not item or item["status"] != "ok":
            gap(key, item["status"] if item else "missing")
            continue
        try:
            h = ev._load_ths(ths, item, midnight, out)
            if p == 7169:
                h["id"] = _pair_key(h["buy_id"], h["sell_id"])
        except Exception as exc:
            gap(key, exc)
            continue
        out[key + "_status"] = "ok"
        out[key + "_sha256"] = item["sha256"]
        score("ths", p, h, data[7175] if p in (7170, 7171) else None)
        del h
    regular = [r for r in scores if r["kind"] != POST]
    out["regular_comparisons"] = len(regular)
    out["all_regular_available"] = len(regular) == 8
    out["all_regular_exact"] = len(regular) == 8 and all(
        r["complete_exact"] for r in regular
    )
    return out, scores, gaps


def _tasks(rows, day, root, args):
    ths = (args.ths_root or root / "ths") / f"dt={day}"
    items = ev._manifest(ths, day)
    live_root = (args.live_root or root / "tdx7719") / f"dt={day}" / "symbols"
    tck = args.tdx_root / f"dt={day}" / "tck"
    folders = {p.name: p for p in live_root.glob("*") if (p / "meta.json").is_file()}
    files = {p.name: p for p in tck.glob("*.bin.gz") if p.is_file()}
    return [
        (
            day,
            r.symbol,
            r.volume,
            r.active,
            folders.get(r.symbol),
            files.get(f"{r.symbol}.bin.gz"),
            ths,
            {p: items[r.symbol, p] for p in ev.KINDS if (r.symbol, p) in items},
        )
        for r in rows.itertuples()
    ]


def _save(folder, stocks, matches, gaps):
    a = pd.DataFrame(stocks)
    b = (
        pd.DataFrame(matches)
        if matches
        else pd.DataFrame(
            columns=[
                "symbol",
                "market",
                "source",
                "kind",
                "live",
                "other",
                "paired",
                "exact",
                "complete_exact",
            ]
        )
    )
    c = pd.DataFrame(gaps, columns=["symbol", "market", "source", "status"])
    for name, frame in [("stocks", a), ("matches", b), ("gaps", c)]:
        frame.to_csv(
            folder / f"{name}.tsv", index=False, sep="\t", float_format="%.17g"
        )
    if len(b):
        g = b.groupby(["market", "source", "kind"])
        totals = g.sum(numeric_only=True, min_count=1)
        totals.insert(0, "stocks", g.size())
        totals.to_csv(folder / "by_market.tsv", sep="\t", float_format="%.17g")
    (folder / "README.txt").write_text(GUIDE, encoding="utf-8")
    return {
        "stocks": len(a),
        "sh_sz": int(a.market.isin(["SH", "SZ"]).sum()),
        "live_ok": sum(r.get("live_status") == "ok" for r in stocks),
        "all_regular_available": sum(
            bool(r.get("all_regular_available")) for r in stocks
        ),
        "all_regular_exact": sum(bool(r.get("all_regular_exact")) for r in stocks),
        "gap_symbols": int(c.symbol.nunique()),
        "gaps_by_source": dict(Counter(c.source)),
    }


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--date", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--tdx-root", type=Path, default=ev.ROOT / "data" / "ashare_l2_raw")
    p.add_argument("--live-root", type=Path)
    p.add_argument("--ths-root", type=Path)
    p.add_argument("--universe", type=Path)
    p.add_argument("--symbols", default="")
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--workers", type=int, default=2)
    args = p.parse_args(argv)
    day = args.date
    date = datetime.strptime(day, "%Y%m%d")
    if date.strftime("%Y%m%d") != day or args.workers < 1 or args.limit < 0:
        p.error("Invalid date, workers or limit")
    root = ev.ROOT / "data" / "l2_compare" / day
    path = args.universe or root / "universe.csv"
    digest = live.digest(path)
    a = pd.read_csv(path, usecols=["symbol", "time", "volume", "active"])
    if (
        a.empty
        or a.isna().any().any()
        or not a.symbol.is_unique
        or not np.isfinite(a.volume).all()
        or (a.volume < 0).any()
        or not a.time.eq(date.date().isoformat()).all()
        or not all(
            live.is_a_share(s) and ev.StockCodeUtil.normalize(s) == s for s in a.symbol
        )
        or digest != live.digest(path)
    ):
        p.error("Invalid universe or changed file")
    if args.symbols:
        names = {ev.StockCodeUtil.normalize(s.strip()) for s in args.symbols.split(",")}
        if names - set(a.symbol):
            p.error("Unknown sample symbol")
        a = a[a.symbol.isin(names)]
    if args.limit:
        a = a.head(args.limit)
    folder = args.output_dir / f"{day}_{datetime.now(ev.SH_TIME).strftime('%H%M%S_%f')}"
    folder.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    tasks = _tasks(a, day, root, args)
    stocks, matches, gaps = [], [], []
    print(folder, len(tasks), "stocks", args.workers, "workers", flush=True)

    def collect(results):
        for i, (row, pairs, missing) in enumerate(results, 1):
            stocks.append(row)
            matches.extend(pairs)
            gaps.extend(missing)
            if i % 100 == 0:
                print(
                    i, len(tasks), "pairs", len(matches), "gaps", len(gaps), flush=True
                )

    if args.workers == 1:
        collect(map(_one, tasks))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            collect(pool.map(_one, tasks, chunksize=2))
    summary = _save(folder, stocks, matches, gaps)
    summary.update(
        day=day, universe_sha256=digest, seconds=round(time.monotonic() - started, 2)
    )
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
