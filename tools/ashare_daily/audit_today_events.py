"""Offline, session-scoped TDX TCK vs elths HD1 event audit.

Outputs are new reports, never input to factor calculations. See README.txt in
each report for comparison keys and the limits of the source definitions.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from operator import itemgetter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, os.getenv("ELTHS_SRC", str(ROOT.parent / "elths" / "src")))

from ashare_daily import l2_io  # noqa: E402
from backend.shared.stock_utils import StockCodeUtil  # noqa: E402
from capture_today_ths import SH_TIME, read_response, valid_market  # noqa: E402

KINDS = {7169: "trade", 7175: "order", 7170: "cancel_buy", 7171: "cancel_sell"}
FIELDS = {
    7169: ("dt1", "dt56", "dt10", "dt13", "dt74", "dt75"),
    7175: ("dt1", "dt56", "dt10", "dt13", "dt12"),
    7170: ("dt37", "dt82", "dt20", "dt13", "dt56"),
    7171: ("dt37", "dt82", "dt20", "dt13", "dt56"),
}
GUIDE = """沪深当日逐笔事件核对，数量单位为股。时间使用上海本地自然日。
stocks.tsv 每股原始计数。matches.tsv 只计两源均可读的流，gaps.tsv 单列缺失、空返回、错误或不支持的来源。
逐笔成交按 TDX seq 与 THS 7169 dt1，另核对买卖双方委托号。TDX rec=1 去掉 C、P，THS 仅至 15:00:00（含）。
盘后单列，TDX P 与 THS 15:00:00 后覆盖时间不同，不能用两边原始总笔数直接判漏。
另查 after_1505 时，ths_post_full_* 是两段不重叠响应的合计。empty 仅表示服务端返回空。
post_totals_equal 只比较盘后笔数和总股数，不代表逐笔相等。缺请求或失败时保留空白。
日线仅按 universe.csv 的 volume 原值验收。float32_only 表示仅把逐笔量转成 float32 后等于日线，未计入逐股精确相等。
原始委托取 TDX 全部 rec=0，沪市用买卖委托号的非零者，深市用 seq，与 THS 7175 dt1 核对。方向对照 THS dt12 低八位。
原始撤单取 TDX rec=1 且 exec=C，以买卖委托号非零者对 THS 7170/7171 dt37。撤单时间用 dt82，dt56 是原单时间。
撤单另按同股 TDX 唯一原委托号回查原价及时间。深圳撤单原始价格可能为零，回查价只作独立说明，不替换原值。
另列公式视图计数。深市因子视图把 rec=0 的 50、49、85 分作 A、D、U，与原生委托和 C 类撤单的分法不同。
在股票和流内，只对两边均正且唯一的 ID 做配对。重复或无效 ID 单列，不做笛卡尔积。所有 *_equal 都是符合条件的配对行数。
stock 级 raw 计数保留各自全部记录。paired 之外的记录可能源于 ID 口径、重复或缺失，不能直接解释成丢包。
TDX 毫秒向下取整到秒，THS 为 Unix 秒。价格和数量直接相等，不设容差。exact 表示 ID、秒、价、量、方向（委托）或买卖委托号（成交）同时相等。
original_exact 按唯一原委托回查，要求撤单秒、撤单股数、原委托秒和原委托价均一致。raw 价量不被覆盖。
只核验共同秒级字段，不证明毫秒级顺序、全天完整性或因子一致。北京市场不参与沪深口径判定。
"""


def _manifest(folder, day):
    """Freeze complete log entries. A half-written line is pending on the next run."""

    def priority(record):
        return record.get("status") == "ok", record.get("captured_at", "")

    items = {}
    for path in sorted(folder.glob("manifest*.jsonl")):
        with path.open(encoding="utf-8") as f:
            for line in f:
                try:
                    item = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if item.get("date") != day or item.get("period") not in KINDS:
                    continue
                key = item["symbol"], item["period"]
                if priority(item) >= priority(items.get(key, {})):
                    items[key] = item
    return items


def _unique(ids):
    """Return indices of positive, unambiguous IDs, sorted once for lookup."""
    idx = np.argsort(ids, kind="stable")
    values = ids[idx]
    dup = values[:-1] == values[1:]
    valid = values > 0
    valid[1:] &= ~dup
    valid[:-1] &= ~dup
    return idx[valid]


def _join(left, right):
    i = _unique(left)
    j = _unique(right)
    if np.array_equal(left[i], right[j]):
        return i, j, len(i), len(j)
    pos = np.searchsorted(right[j], left[i])
    valid = pos < len(j)
    k = i[valid]
    m = j[pos[valid]]
    same = left[k] == right[m]
    return k[same], m[same], len(i), len(j)


def _compare(t, h, orders=None):
    i, j, nt, nh = _join(t["id"], h["id"])
    stats = {
        "tdx": len(t["id"]),
        "ths": len(h["id"]),
        "tdx_unique_id": nt,
        "ths_unique_id": nh,
        "paired": len(i),
    }
    for prefix, frame, count in (("tdx", t, nt), ("ths", h, nh)):
        missing = int((frame["id"] <= 0).sum())
        stats[prefix + "_missing_id"] = missing
        stats[prefix + "_duplicate_id_rows"] = len(frame["id"]) - count - missing
        stats[prefix + "_unpaired_unique"] = count - len(i)
    same = np.ones(len(i), dtype=bool)
    for name in ("second", "price", "shares", "buy_id", "sell_id", "side"):
        if name in h:
            eq = t[name][i] == h[name][j]
            stats[name + "_equal"] = int(eq.sum())
            same &= eq
    stats["second_shares_equal"] = int(
        ((t["second"][i] == h["second"][j]) & (t["shares"][i] == h["shares"][j])).sum()
    )
    stats["exact"] = int(same.sum())
    stats["complete_exact"] = 0 < stats["tdx"] == stats["ths"] == stats["exact"]
    if orders is not None:
        # Only resolve an order when its original exchange ID is unique.
        k, m, _, _ = _join(orders["id"], t["id"][i])
        price = orders["price"][k] == h["price"][j[m]]
        original = orders["second"][k] == h["created"][j[m]]
        qty = t["shares"][i[m]] == h["shares"][j[m]]
        second = t["second"][i[m]] == h["second"][j[m]]
        stats.update(
            original_found=len(k),
            original_price_equal=int(price.sum()),
            original_time_equal=int(original.sum()),
            original_exact=int((price & original & qty & second).sum()),
        )
    return stats


def _volume(out, prefix, values):
    amount = int(values.sum(dtype=np.int64))
    out[prefix + "_trade_volume"] = amount
    out[prefix + "_daily_diff"] = amount - out["daily_volume"]
    out[prefix + "_daily_equal"] = amount == out["daily_volume"]
    out[prefix + "_float32_only"] = (
        amount != out["daily_volume"]
        and float(np.float32(amount)) == out["daily_volume"]
    )


def _tdx(x, market, out):
    rec = x["rec_type"]
    op = x["exec_type_or_side"]
    ot = x["order_type_or_side"]
    ts = x["time_ms"] // 1000
    if np.any((ts // 10000 >= 24) | (ts // 100 % 100 >= 60) | (ts % 100 >= 60)):
        raise ValueError("invalid_tck_time")
    secs = (ts // 10000) * 3600 + (ts // 100 % 100) * 60 + ts % 100
    bid, ask = x["buy_order_id"], x["sell_order_id"]
    oid = np.maximum(bid, ask)
    qty = x["volume_shares"]
    orig = rec == 0
    cancel = (rec == 1) & (op == 67)
    trades = (rec == 1) & (op != 67) & (op != 80)
    post = (rec == 1) & (op == 80)
    out.update(
        tdx_records=len(ts),
        tdx_post_count=int(post.sum()),
        tdx_post_volume=int(qty[post].sum()),
        tdx_cancel_count=int(cancel.sum()),
        tdx_cancel_price_zero=int((x["price"][cancel] == 0).sum()),
        tdx_order_seq_diff=int((x["seq"][orig] != oid[orig]).sum()),
        tdx_trade_after_1500=int((trades & (secs > 54000)).sum()),
    )
    _volume(out, "tdx", qty[trades])
    if market == "SZ":
        order_id = x["seq"]
        buy = cancel & (bid > 0) & (ask == 0)
        sell = cancel & (ask > 0) & (bid == 0)
        out.update(
            formula_A=int((orig & (ot == 50)).sum()),
            formula_D=int((orig & (ot == 49)).sum()),
            formula_U=int((orig & (ot == 85)).sum()),
        )
    else:
        order_id = oid
        buy = cancel & (ot == 66)
        sell = cancel & (ot == 83)
        out.update(
            formula_A=int((orig & np.isin(op, [66, 83])).sum()),
            formula_D=int(cancel.sum()),
            formula_U=0,
        )
    out["tdx_cancel_unknown_side"] = int((cancel & ~(buy | sell)).sum())

    def view(mask, ids):
        return {
            "id": ids[mask],
            "second": secs[mask],
            "price": x["price"][mask],
            "shares": qty[mask],
        }

    data = {
        7169: view(trades, x["seq"]),
        7175: view(orig, order_id),
        7170: view(buy, oid),
        7171: view(sell, oid),
    }
    data[7169].update(buy_id=bid[trades], sell_id=ask[trades])
    data[7175]["side"] = np.select([op[orig] == 66, op[orig] == 83], [1, 2], default=-1)
    for p, stream in data.items():
        out["tdx_" + KINDS[p] + "_count"] = len(stream["id"])
    return data


def _ths(rows, p, midnight, out):
    names = FIELDS[p]
    values = np.fromiter(
        map(itemgetter(*names), rows), dtype=(np.float64, len(names)), count=len(rows)
    )
    if not len(values) or not np.isfinite(values).all():
        raise ValueError("invalid_hd1_values")
    ids, second, price, qty, *more = values.T
    for v in [ids, second, qty, *more]:
        if not np.array_equal(v, np.trunc(v)):
            raise ValueError("fractional_hd1_integer")
    second = second.astype(np.int64) - midnight
    if (second < 0).any() or (second >= 86400).any():
        raise ValueError("wrong_hd1_day")
    result = {
        "id": ids.astype(np.int64),
        "second": second,
        "price": price,
        "shares": qty.astype(np.int64),
    }
    if p == 7169:
        result.update(buy_id=more[0], sell_id=more[1])
        post = second > 54000
        out.update(
            ths_post_count=int(post.sum()),
            ths_post_volume=int(qty[post].sum()),
            ths_raw_trade_count=len(values),
        )
        result = {k: v[~post] for k, v in result.items()}
        _volume(out, "ths", result["shares"])
    elif p == 7175:
        result["side"] = more[0].astype(np.int64) & 255
    else:
        result["created"] = more[0].astype(np.int64) - midnight
    out["ths_" + KINDS[p] + "_count"] = len(result["id"])
    return result


def _load_ths(folder, entry, midnight, out):
    from elths import _native
    from elths.l2 import _hd1_header

    raw = read_response(folder, entry)
    code, market = StockCodeUtil.split_suffix(entry["symbol"])
    period = entry["period"]
    request = entry["request"]
    if not valid_market(market, request["market"]) or not request[
        "datetime_expr"
    ].startswith(f"{period}("):
        raise ValueError("wrong_hd1_request")
    rows = _native.parse_hd1_response(raw)
    if _hd1_header(raw)[0] != len(rows) or len(rows) != entry["rows"]:
        raise ValueError("hd1_count_mismatch")
    if any(r.get("code") and r["code"] != code for r in rows):
        raise ValueError("wrong_hd1_symbol")
    return _ths(rows, period, midnight, out)


def _post(appendix, ths, midnight, out):
    status = appendix["status"]
    out["ths_after_1505"] = status
    if status == "ok":
        if not 54300 < appendix["first_sec"] <= appendix["last_sec"] <= 57900:
            raise ValueError("overlapping_post_interval")
        tail = {"daily_volume": out["daily_volume"]}
        _load_ths(ths / "after_1505", appendix, midnight, tail)
        if tail["ths_raw_trade_count"] != tail["ths_post_count"]:
            raise ValueError("regular_trade_in_post_interval")
        count, volume = tail["ths_post_count"], tail["ths_post_volume"]
    elif status == "empty":
        count, volume = 0, 0
    else:
        raise ValueError("incomplete_post_query")
    out["ths_after_1505_count"] = count
    out["ths_after_1505_volume"] = volume
    out["ths_post_full_count"] = count + out["ths_post_count"]
    out["ths_post_full_volume"] = volume + out["ths_post_volume"]
    if "tdx_post_count" in out:
        out["post_totals_equal"] = (
            out["tdx_post_count"] == out["ths_post_full_count"]
            and out["tdx_post_volume"] == out["ths_post_full_volume"]
        )


def _one(task):
    day, symbol, volume, active, tdx_path, ths, entries, appendix = task
    market = StockCodeUtil.exchange(symbol)
    out = {
        "date": day,
        "symbol": symbol,
        "market": market,
        "active": active,
        "daily_volume": volume,
    }
    gaps = []
    scores = []

    def gap(source, status):
        out[source + "_status"] = status
        gaps.append(
            {
                "symbol": symbol,
                "market": market,
                "active": active,
                "source": source,
                "status": status,
            }
        )

    if market not in {"SH", "SZ"}:
        gap("market", "unsupported")
        return out, scores, gaps
    midnight = int(datetime.strptime(day, "%Y%m%d").replace(tzinfo=SH_TIME).timestamp())
    t = {}
    if tdx_path is None:
        gap("tdx", "missing")
    else:
        try:
            header, x = l2_io.read_colbin(tdx_path)
            if not header["record_count"]:
                raise ValueError("empty_tck")
            t = _tdx(x, market, out)
            del x
            out["tdx_status"] = "ok"
        except Exception as exc:
            gap("tdx", type(exc).__name__ + ":" + str(exc)[:120])
    for p, kind in KINDS.items():
        name = f"ths_{p}"
        entry = entries.get(p)
        if not entry or entry["status"] != "ok":
            status = entry["status"] if entry else "missing"
            if entry and entry.get("error"):
                status += ":" + str(entry["error"])[:80]
            gap(name, status)
            continue
        try:
            h = _load_ths(ths, entry, midnight, out)
            out[name + "_status"] = "ok"
        except Exception as exc:
            gap(name, type(exc).__name__ + ":" + str(exc)[:120])
            continue
        if p in t:
            stats = _compare(t[p], h, t[7175] if p in (7170, 7171) else None)
            scores.append({"symbol": symbol, "market": market, "kind": kind, **stats})
    if "ths_cancel_buy_count" in out and "ths_cancel_sell_count" in out:
        out["ths_cancel_count"] = (
            out["ths_cancel_buy_count"] + out["ths_cancel_sell_count"]
        )
    if "tdx_trade_volume" in out and "ths_trade_volume" in out:
        out["tdx_minus_ths_shares"] = out["tdx_trade_volume"] - out["ths_trade_volume"]
    if "ths_post_count" in out and appendix is not None:
        try:
            if entries[7169]["last_sec"] > 54300:
                raise ValueError("overlapping_main_interval")
            _post(appendix, ths, midnight, out)
        except Exception as exc:
            gap("ths_after_1505", type(exc).__name__ + ":" + str(exc)[:120])
    out["streams_compared"] = len(scores)
    return out, scores, gaps


def _save(folder, stocks, matches, gaps):
    a = pd.DataFrame(stocks)
    fields = [
        "symbol",
        "market",
        "kind",
        "tdx",
        "ths",
        "tdx_unique_id",
        "ths_unique_id",
        "paired",
        "exact",
        "complete_exact",
    ]
    b = pd.DataFrame(matches) if matches else pd.DataFrame(columns=fields)
    c = pd.DataFrame(gaps, columns=["symbol", "market", "active", "source", "status"])
    for name, frame in [("stocks", a), ("matches", b), ("gaps", c)]:
        frame.to_csv(
            folder / f"{name}.tsv", index=False, sep="\t", float_format="%.17g"
        )
    if len(b):
        data = b.groupby(["market", "kind"])
        totals = data.sum(numeric_only=True, min_count=1)
        totals.insert(0, "stocks", data.size())
        totals.to_csv(folder / "by_market.tsv", sep="\t", float_format="%.17g")
    (folder / "README.txt").write_text(GUIDE, encoding="utf-8")
    return {
        "stocks": len(a),
        "symbols_with_gaps": c.symbol.nunique(),
        "pair_streams": len(b),
        "all_four_streams_available": int(
            (a.get("streams_compared", pd.Series(dtype=int)) == 4).sum()
        ),
        "gap_counts": dict(Counter(c.source + ":" + c.status)),
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--date", required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--symbols", default="")
    ap.add_argument("--tdx-root", type=Path, default=ROOT / "data" / "ashare_l2_raw")
    ap.add_argument("--ths-root", type=Path)
    ap.add_argument("--universe", type=Path)
    args = ap.parse_args(argv)
    day = args.date
    try:
        valid = datetime.strptime(day, "%Y%m%d").strftime("%Y%m%d") == day
    except ValueError:
        valid = False
    if args.workers < 1 or args.limit < 0 or not valid:
        ap.error("Expected YYYYMMDD, positive workers and nonnegative limit")
    root = ROOT / "data" / "l2_compare" / day
    path = args.universe or root / "universe.csv"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    a = pd.read_csv(path, usecols=["symbol", "time", "volume", "active"])
    if (
        a.empty
        or a.symbol.isna().any()
        or not a.symbol.is_unique
        or not np.isfinite(a.volume).all()
        or (a.volume < 0).any()
        or hashlib.sha256(path.read_bytes()).hexdigest() != digest
        or not a.time.eq(datetime.strptime(day, "%Y%m%d").date().isoformat()).all()
        or any(
            not StockCodeUtil.split_suffix(s)[0] or StockCodeUtil.normalize(s) != s
            for s in a.symbol
        )
    ):
        ap.error("Invalid universe")
    if args.symbols:
        symbols = {StockCodeUtil.normalize(t.strip()) for t in args.symbols.split(",")}
        if symbols - set(a.symbol):
            ap.error("Unrecognized sample symbols")
        a = a[a.symbol.isin(symbols)]
    if args.limit:
        a = a.head(args.limit)
    ths = (args.ths_root or root / "ths") / f"dt={day}"
    tdx = args.tdx_root / f"dt={day}" / "tck"
    folder = args.output_dir / f"{day}_{datetime.now(SH_TIME).strftime('%H%M%S_%f')}"
    folder.mkdir(parents=True, exist_ok=False)
    tick = time.monotonic()
    items = _manifest(ths, day)
    tails = _manifest(ths / "after_1505", day)
    files = {p.name: p for p in tdx.glob("*.bin.gz")}
    tasks = [
        (
            day,
            r.symbol,
            r.volume,
            r.active,
            files.get(f"{r.symbol}.bin.gz"),
            ths,
            {p: items[r.symbol, p] for p in KINDS if (r.symbol, p) in items},
            tails.get((r.symbol, 7169)),
        )
        for r in a.itertuples()
    ]
    stocks, matches, gaps = [], [], []
    print(folder, "stocks", len(tasks), "workers", args.workers, flush=True)

    def collect(results):
        for i, (row, comp, missing) in enumerate(results, 1):
            stocks.append(row)
            matches.extend(comp)
            gaps.extend(missing)
            if i % 100 == 0:
                print(
                    i,
                    len(tasks),
                    "comparisons",
                    len(matches),
                    "gaps",
                    len(gaps),
                    "seconds",
                    round(time.monotonic() - tick, 1),
                    flush=True,
                )

    if args.workers == 1:
        collect(map(_one, tasks))
    else:
        with ProcessPoolExecutor(args.workers) as pool:
            collect(pool.map(_one, tasks, chunksize=2))
    summary = _save(folder, stocks, matches, gaps)
    summary.update(
        day=day,
        universe_sha256=digest,
        seconds=round(time.monotonic() - tick, 2),
    )
    (folder / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
