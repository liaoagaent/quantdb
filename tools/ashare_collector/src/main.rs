//! A-share standalone L2 raw collector (Rust).
//!
//! Phase P2 collector: downloads historical/current-day `.tck` (逐笔成交/委托/撤单)
//! and `.img` (3秒十档快照) from the eltdx `hishf` high-frequency history channel,
//! decodes them with eltdx-l2 and writes compact columnar binary files (.bin.gz)
//! compatible with the Python reader in tools/ashare_daily/ashare_daily/l2_io.py.
//!
//! Usage:
//!   ashare-collector l2 --date 20261221 --codes-file codes.txt \
//!       --out-root data/ashare_l2_raw --kinds tck,img --workers 8
//!
//! Output layout:
//!   <out-root>/dt=YYYYMMDD/tck/<600519.SH>.bin.gz
//!   <out-root>/dt=YYYYMMDD/img/<600519.SH>.bin.gz
//!   <out-root>/dt=YYYYMMDD/manifest.jsonl
//!   <out-root>/dt=YYYYMMDD/summary.json
//!
//! Binary file format (gzip-compressed):
//!   magic bytes: "AQCOL001" (8 bytes)
//!   header_len:  u32 LE
//!   header_json: UTF-8 JSON (schema/date/symbol/record_count/columns)
//!   column blocks in declared order, little-endian raw values:
//!     fixed-width scalars: one value per record
//!     array columns (e.g. bid_px[10]): record-major flattened (record0 elems..., record1 elems...)

use std::collections::{BTreeMap, HashSet, VecDeque};
use std::error::Error;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use eltdx_l2::{
    audit_hishf_img_file, parse_hishf_tck_file, HishfConfig, HishfImgSnapshot, HishfKind,
    HishfSession, HishfTckRecord, L2Credentials,
};
use flate2::write::GzEncoder;
use flate2::Compression;
use serde_json::{json, Value};

type AnyResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

const BIN_MAGIC: &[u8; 8] = b"AQCOL001";
const TCK_COLUMNS: &[(&str, &str)] = &[
    ("rec_type", "u2"),
    ("time_ms", "u4"),
    ("price", "f8"),
    ("volume_shares", "u4"),
    ("channel", "u4"),
    ("seq", "u4"),
    ("order_type_or_side", "u1"),
    ("exec_type_or_side", "u1"),
    ("buy_order_id", "u4"),
    ("sell_order_id", "u4"),
];
const IMG_COLUMNS: &[(&str, &str)] = &[
    ("time_ms", "u4"),
    ("pre_close", "f8"),
    ("open", "f8"),
    ("high", "f8"),
    ("low", "f8"),
    ("last", "f8"),
    ("limit_up", "f8"),
    ("limit_down", "f8"),
    ("weighted_bid_price", "f8"),
    ("weighted_ask_price", "f8"),
    ("total_amount", "f8"),
    ("total_trades", "u8"),
    ("total_volume_shares", "u8"),
    ("total_bid_volume_shares", "u8"),
    ("total_ask_volume_shares", "u8"),
    ("bid_px[10]", "f8"),
    ("ask_px[10]", "f8"),
    ("bid_vol[10]", "u8"),
    ("ask_vol[10]", "u8"),
    ("bid_shares[10]", "u8"),
    ("ask_shares[10]", "u8"),
    ("bid_shares_valid[10]", "u1"),
    ("ask_shares_valid[10]", "u1"),
    ("totals_valid[4]", "u1"),
];

fn print_usage() {
    eprintln!(
        r#"ashare-collector - A-share L2 raw data collector (Rust)

Subcommands:
  replay  replay YYYYMMDD SYMBOL FILE.img|FILE.tck OUT_ROOT (offline, no overwrite)
  l2      Collect .tck (逐笔成交/委托/撤单) and .img (3秒十档快照) raw data

l2 options:
  --date YYYYMMDD            交易日期（必填，也支持 YYYY-MM-DD）
  --codes-file PATH          股票代码文件（每行一个，支持 600519.SH / sh600519 / 600519）
  --codes CSV                直接传代码，逗号分隔
  --out-root PATH            输出根目录（默认 data/ashare_l2_raw）
  --kinds tck,img            采集类型（默认 tck,img）
  --workers N                并发连接数（默认 8）
  --credentials PATH         eltdx L2 凭证目录（默认 env ELTDX_L2_CREDENTIALS 或 D:\l2capture）
  --hosts H1:PORT,H2:PORT    覆盖 hishf 服务器列表
  --timeout-ms N             连接/IO 超时毫秒（默认 15000）
  --delay-ms N               每完成一只股票后的休眠毫秒（默认 0）
  --retries N                单只股票失败重试次数（默认 2）
  --limit N                  仅处理前 N 只（调试）
  --progress-every N         每 N 只打印一次进度（默认 100）
  --force                    覆盖已存在的输出文件
  --help                     打印帮助

说明：默认走 eltdx hishf 历史高频通道（2020-12 起，盘后当前交易日也可取）。
"#
    );
}

#[derive(Debug, Clone)]
struct L2Args {
    date: u32,
    codes: Vec<Symbol>,
    out_root: PathBuf,
    kinds: Vec<Kind>,
    workers: usize,
    credentials: PathBuf,
    hosts: Option<Vec<String>>,
    timeout_ms: u64,
    delay_ms: u64,
    retries: usize,
    progress_every: usize,
    force: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Kind {
    Tck,
    Img,
}

impl Kind {
    fn as_str(self) -> &'static str {
        match self {
            Kind::Tck => "tck",
            Kind::Img => "img",
        }
    }
}

#[derive(Debug, Clone)]
struct Symbol {
    /// 6-digit code with exchange prefix, e.g. sh600519 / sz000001
    code8: String,
    /// Canonical suffix symbol used by QuantDB lake, e.g. 600519.SH
    symbol: String,
}

fn parse_date(raw: &str) -> AnyResult<u32> {
    let compact: String = raw.chars().filter(|c| c.is_ascii_digit()).collect();
    if compact.len() != 8 {
        return Err(format!("invalid --date {raw:?}, expect YYYYMMDD").into());
    }
    let value: u32 = compact
        .parse()
        .map_err(|_| format!("invalid --date {raw:?}"))?;
    let month = (value / 100) % 100;
    let day = value % 100;
    let year = value / 10_000;
    let max_day = match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    };
    if !(1990..=2100).contains(&year) || !(1..=12).contains(&month) || !(1..=max_day).contains(&day) {
        return Err(format!("invalid --date {raw:?}").into());
    }
    Ok(value)
}

fn infer_market(code6: &str) -> AnyResult<&'static str> {
    if code6.len() != 6 || !code6.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid stock code {code6:?}").into());
    }
    if code6.starts_with("92") {
        return Ok("bj");
    }
    match code6.as_bytes()[0] {
        b'6' | b'9' => Ok("sh"),
        b'0' | b'1' | b'2' | b'3' => Ok("sz"),
        b'8' | b'4' => Ok("bj"),
        _ => Err(format!("cannot infer market for code {code6:?}").into()),
    }
}

fn normalize_symbol(raw: &str) -> AnyResult<Symbol> {
    let text = raw.trim().to_ascii_lowercase();
    if text.is_empty() {
        return Err("empty symbol".into());
    }
    let (market, code6) = if let Some((code, mk)) = text.split_once('.') {
        let mk = match mk {
            "sh" => "sh",
            "sz" => "sz",
            "bj" => "bj",
            _ => return Err(format!("unknown market suffix in {raw:?}").into()),
        };
        (mk, code.to_string())
    } else if text.len() == 8 && text.bytes().all(|b| b.is_ascii_alphanumeric()) {
        let (prefix, code) = text.split_at(2);
        let mk = match prefix {
            "sh" => "sh",
            "sz" => "sz",
            "bj" => "bj",
            _ => return Err(format!("unknown market prefix in {raw:?}").into()),
        };
        (mk, code.to_string())
    } else if text.len() == 6 && text.bytes().all(|b| b.is_ascii_digit()) {
        (infer_market(&text)?, text)
    } else {
        return Err(format!("invalid symbol {raw:?}").into());
    };
    if code6.len() != 6 || !code6.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("invalid stock code in {raw:?}").into());
    }
    let mk_upper = market.to_ascii_uppercase();
    Ok(Symbol {
        code8: format!("{market}{code6}"),
        symbol: format!("{code6}.{mk_upper}"),
    })
}

fn read_codes_file(path: &Path) -> AnyResult<Vec<String>> {
    let text = fs::read_to_string(path)
        .map_err(|e| format!("failed to read codes file {}: {e}", path.display()))?;
    Ok(text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty() && !line.starts_with('#'))
        .map(|line| line.split(',').next().unwrap_or(line).trim().to_string())
        .collect())
}

fn parse_kinds(raw: &str) -> AnyResult<Vec<Kind>> {
    let mut out = Vec::new();
    for part in raw.split(',') {
        match part.trim().to_ascii_lowercase().as_str() {
            "" => {}
            "tck" => {
                if !out.contains(&Kind::Tck) {
                    out.push(Kind::Tck)
                }
            }
            "img" => {
                if !out.contains(&Kind::Img) {
                    out.push(Kind::Img)
                }
            }
            other => return Err(format!("unknown --kinds item {other:?}, expect tck,img").into()),
        }
    }
    if out.is_empty() {
        return Err("--kinds must not be empty".into());
    }
    Ok(out)
}

fn parse_l2_args(args: &[String]) -> AnyResult<L2Args> {
    let mut date: Option<u32> = None;
    let mut codes_file: Option<PathBuf> = None;
    let mut codes_inline: Option<String> = None;
    let mut out_root = PathBuf::from("data/ashare_l2_raw");
    let mut kinds_raw = "tck,img".to_string();
    let mut workers: usize = 8;
    let mut credentials = std::env::var("ELTDX_L2_CREDENTIALS")
        .ok()
        .filter(|v| !v.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(r"D:\l2capture"));
    let mut hosts: Option<Vec<String>> = None;
    let mut timeout_ms: u64 = 15_000;
    let mut delay_ms: u64 = 0;
    let mut retries: usize = 2;
    let mut limit: usize = 0;
    let mut progress_every: usize = 100;
    let mut force = false;

    let mut i = 0;
    while i < args.len() {
        let arg = args[i].as_str();
        let mut take_value = |name: &str| -> AnyResult<String> {
            i += 1;
            args.get(i)
                .cloned()
                .ok_or_else(|| format!("missing value for {name}").into())
        };
        match arg {
            "--date" => date = Some(parse_date(&take_value("--date")?)?),
            "--codes-file" => codes_file = Some(PathBuf::from(take_value("--codes-file")?)),
            "--codes" => codes_inline = Some(take_value("--codes")?),
            "--out-root" => out_root = PathBuf::from(take_value("--out-root")?),
            "--kinds" => kinds_raw = take_value("--kinds")?,
            "--workers" => {
                workers = take_value("--workers")?
                    .parse()
                    .map_err(|_| "invalid --workers".to_string())?
            }
            "--credentials" => credentials = PathBuf::from(take_value("--credentials")?),
            "--hosts" => {
                hosts = Some(
                    take_value("--hosts")?
                        .split(',')
                        .map(|s| s.trim().to_string())
                        .filter(|s| !s.is_empty())
                        .collect(),
                )
            }
            "--timeout-ms" => {
                timeout_ms = take_value("--timeout-ms")?
                    .parse()
                    .map_err(|_| "invalid --timeout-ms".to_string())?
            }
            "--delay-ms" => {
                delay_ms = take_value("--delay-ms")?
                    .parse()
                    .map_err(|_| "invalid --delay-ms".to_string())?
            }
            "--retries" => {
                retries = take_value("--retries")?
                    .parse()
                    .map_err(|_| "invalid --retries".to_string())?
            }
            "--limit" => {
                limit = take_value("--limit")?
                    .parse()
                    .map_err(|_| "invalid --limit".to_string())?
            }
            "--progress-every" => {
                progress_every = take_value("--progress-every")?
                    .parse()
                    .map_err(|_| "invalid --progress-every".to_string())?
            }
            "--force" => force = true,
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument {other:?} (try --help)").into()),
        }
        i += 1;
    }

    let date = date.ok_or("--date is required")?;
    let mut raw_codes = Vec::new();
    if let Some(path) = &codes_file {
        raw_codes.extend(read_codes_file(path)?);
    }
    if let Some(inline) = &codes_inline {
        raw_codes.extend(
            inline
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty()),
        );
    }
    if raw_codes.is_empty() {
        return Err("either --codes-file or --codes is required".into());
    }
    let mut seen = HashSet::new();
    let mut codes = Vec::new();
    for raw in raw_codes {
        let sym = normalize_symbol(&raw)?;
        if seen.insert(sym.symbol.clone()) {
            codes.push(sym);
        }
    }
    if limit > 0 && codes.len() > limit {
        codes.truncate(limit);
    }
    if workers == 0 {
        workers = 1;
    }
    if workers > codes.len() {
        workers = codes.len().max(1);
    }
    if timeout_ms < 100 {
        return Err("--timeout-ms must be >= 100".into());
    }
    Ok(L2Args {
        date,
        codes,
        out_root,
        kinds: parse_kinds(&kinds_raw)?,
        workers,
        credentials,
        hosts,
        timeout_ms,
        delay_ms,
        retries,
        progress_every: progress_every.max(1),
        force,
    })
}

fn write_header<W: Write>(
    w: &mut W,
    kind: &str,
    date: u32,
    symbol: &str,
    records: usize,
    columns: &[(&str, &str)],
    source: &Value,
) -> AnyResult<()> {
    let header = json!({
        "version": if kind == "img" { 2 } else { 1 },
        "collector_version": env!("CARGO_PKG_VERSION"),
        "source": source,
        "units": if kind == "img" {
            json!({"bid_vol": "lots", "ask_vol": "lots", "bid_shares": "shares", "ask_shares": "shares"})
        } else {
            json!({"volume_shares": "shares"})
        },
        "kind": kind,
        "date": date,
        "symbol": symbol,
        "record_count": records,
        "columns": columns.iter().map(|(n, d)| json!({"name": n, "dtype": d})).collect::<Vec<_>>(),
    });
    let bytes = serde_json::to_vec(&header)?;
    w.write_all(BIN_MAGIC)?;
    w.write_all(&(bytes.len() as u32).to_le_bytes())?;
    w.write_all(&bytes)?;
    Ok(())
}

fn write_u16<W: Write>(w: &mut W, values: impl Iterator<Item = u16>) -> AnyResult<()> {
    for v in values {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}
fn write_u32<W: Write>(w: &mut W, values: impl Iterator<Item = u32>) -> AnyResult<()> {
    for v in values {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}
fn write_u64<W: Write>(w: &mut W, values: impl Iterator<Item = u64>) -> AnyResult<()> {
    for v in values {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}
fn write_f64<W: Write>(w: &mut W, values: impl Iterator<Item = f64>) -> AnyResult<()> {
    for v in values {
        w.write_all(&v.to_le_bytes())?;
    }
    Ok(())
}
fn write_u8<W: Write>(w: &mut W, values: impl Iterator<Item = u8>) -> AnyResult<()> {
    for v in values {
        w.write_all(&[v])?;
    }
    Ok(())
}

fn write_tck(path: &Path, date: u32, symbol: &str, records: &[HishfTckRecord], source: &Value) -> AnyResult<u64> {
    let tmp = path.with_file_name(format!(
        "{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("tck")
    ));
    let out = File::create(&tmp)?;
    let mut gz = GzEncoder::new(out, Compression::fast());
    write_header(&mut gz, "tck", date, symbol, records.len(), TCK_COLUMNS, source)?;
    write_u16(&mut gz, records.iter().map(|r| r.rec_type))?;
    write_u32(&mut gz, records.iter().map(|r| r.time_ms))?;
    write_f64(&mut gz, records.iter().map(|r| r.price))?;
    write_u32(&mut gz, records.iter().map(|r| r.volume_shares))?;
    write_u32(&mut gz, records.iter().map(|r| r.channel))?;
    write_u32(&mut gz, records.iter().map(|r| r.seq))?;
    write_u8(&mut gz, records.iter().map(|r| r.order_type_or_side))?;
    write_u8(&mut gz, records.iter().map(|r| r.exec_type_or_side))?;
    write_u32(&mut gz, records.iter().map(|r| r.buy_order_id))?;
    write_u32(&mut gz, records.iter().map(|r| r.sell_order_id))?;
    gz.flush()?;
    let mut out = gz.finish()?;
    out.flush()?;
    drop(out);
    let size = fs::metadata(&tmp)?.len();
    fs::rename(&tmp, path)?;
    Ok(size)
}

fn snapshot_levels(s: &HishfImgSnapshot) -> ([f64; 10], [f64; 10], [u64; 10], [u64; 10]) {
    let mut bid_px = [0.0_f64; 10];
    let mut ask_px = [0.0_f64; 10];
    let mut bid_vol = [0_u64; 10];
    let mut ask_vol = [0_u64; 10];
    for (i, lvl) in s.bids.iter().take(10).enumerate() {
        bid_px[i] = lvl.price;
        bid_vol[i] = lvl.volume;
    }
    for (i, lvl) in s.asks.iter().take(10).enumerate() {
        ask_px[i] = lvl.price;
        ask_vol[i] = lvl.volume;
    }
    (bid_px, ask_px, bid_vol, ask_vol)
}

fn write_img(path: &Path, date: u32, symbol: &str, snapshots: &[HishfImgSnapshot], source: &Value) -> AnyResult<u64> {
    let tmp = path.with_file_name(format!(
        "{}.tmp",
        path.file_name().and_then(|s| s.to_str()).unwrap_or("img")
    ));
    let out = File::create(&tmp)?;
    let mut gz = GzEncoder::new(out, Compression::fast());
    write_header(&mut gz, "img", date, symbol, snapshots.len(), IMG_COLUMNS, source)?;
    write_u32(&mut gz, snapshots.iter().map(|s| s.time_ms))?;
    write_f64(&mut gz, snapshots.iter().map(|s| s.pre_close))?;
    write_f64(&mut gz, snapshots.iter().map(|s| s.open))?;
    write_f64(&mut gz, snapshots.iter().map(|s| s.high))?;
    write_f64(&mut gz, snapshots.iter().map(|s| s.low))?;
    write_f64(&mut gz, snapshots.iter().map(|s| s.last))?;
    write_f64(&mut gz, snapshots.iter().map(|s| s.limit_up))?;
    write_f64(&mut gz, snapshots.iter().map(|s| s.limit_down))?;
    write_f64(&mut gz, snapshots.iter().map(|s| s.weighted_bid_price))?;
    write_f64(&mut gz, snapshots.iter().map(|s| s.weighted_ask_price))?;
    write_f64(&mut gz, snapshots.iter().map(|s| s.total_amount))?;
    write_u64(&mut gz, snapshots.iter().map(|s| s.total_trades))?;
    write_u64(&mut gz, snapshots.iter().map(|s| s.total_volume_shares))?;
    write_u64(&mut gz, snapshots.iter().map(|s| s.total_bid_volume_shares))?;
    write_u64(&mut gz, snapshots.iter().map(|s| s.total_ask_volume_shares))?;
    // array columns, record-major
    let mut all_bid_px = Vec::with_capacity(snapshots.len() * 10);
    let mut all_ask_px = Vec::with_capacity(snapshots.len() * 10);
    let mut all_bid_vol = Vec::with_capacity(snapshots.len() * 10);
    let mut all_ask_vol = Vec::with_capacity(snapshots.len() * 10);
    for s in snapshots {
        let (bp, ap, bv, av) = snapshot_levels(s);
        all_bid_px.extend_from_slice(&bp);
        all_ask_px.extend_from_slice(&ap);
        all_bid_vol.extend_from_slice(&bv);
        all_ask_vol.extend_from_slice(&av);
    }
    write_f64(&mut gz, all_bid_px.into_iter())?;
    write_f64(&mut gz, all_ask_px.into_iter())?;
    write_u64(&mut gz, all_bid_vol.into_iter())?;
    write_u64(&mut gz, all_ask_vol.into_iter())?;
    write_u64(&mut gz, snapshots.iter().flat_map(|s| s.bid_shares))?;
    write_u64(&mut gz, snapshots.iter().flat_map(|s| s.ask_shares))?;
    write_u8(&mut gz, snapshots.iter().flat_map(|s| s.bid_shares_valid).map(u8::from))?;
    write_u8(&mut gz, snapshots.iter().flat_map(|s| s.ask_shares_valid).map(u8::from))?;
    write_u8(&mut gz, snapshots.iter().flat_map(|s| s.totals_valid).map(u8::from))?;
    gz.flush()?;
    let mut out = gz.finish()?;
    out.flush()?;
    drop(out);
    let size = fs::metadata(&tmp)?.len();
    fs::rename(&tmp, path)?;
    Ok(size)
}

fn output_path(root: &Path, date: u32, kind: Kind, symbol: &str) -> PathBuf {
    root.join(format!("dt={date}"))
        .join(kind.as_str())
        .join(format!("{symbol}.bin.gz"))
}

struct KindOutcome {
    status: &'static str,
    records: u64,
    bytes: u64,
    error: Option<String>,
}

async fn fetch_file(
    session: &mut Option<HishfSession>,
    config: &HishfConfig,
    sym: &Symbol,
    date: u32,
    kind: HishfKind,
    retries: usize,
) -> Result<(Value, Vec<u8>), String> {
    let mut last_err = String::new();
    for attempt in 0..=retries {
        if attempt > 0 {
            tokio::time::sleep(Duration::from_millis(300 * attempt as u64)).await;
        }
        if session.is_none() {
            match HishfSession::connect(config.clone()).await {
                Ok(s) => *session = Some(s),
                Err(e) => {
                    last_err = format!("connect: {e}");
                    continue;
                }
            }
        }
        let conn = session.as_mut().expect("session checked");
        match conn.download_raw(&sym.code8, date, kind).await {
            Ok((meta, raw)) => {
                let source = json!({"size": meta.size, "declared_md5": meta.md5});
                return Ok((source, raw));
            }
            Err(e) => {
                if matches!(&e, eltdx_l2::L2Error::Config(msg) if msg.starts_with("服务器无历史文件")) {
                    return Err(format!("missing: {e}"));
                }
                last_err = format!("download: {e}");
                *session = None;
            }
        }
    }
    Err(last_err)
}

fn decode_and_write(
    path: &Path, date: u32, sym: &Symbol, kind: Kind, raw: &[u8], mut source: Value,
) -> AnyResult<KindOutcome> {
    let (n, bytes, no_trades) = match kind {
        Kind::Tck => {
            let records = parse_hishf_tck_file(raw)?;
            let trades = records.iter().filter(|r| r.rec_type == 1 && r.exec_type_or_side != b'C').count();
            source["trade_count"] = json!(trades);
            let bytes = write_tck(path, date, &sym.symbol, &records, &source)?;
            (records.len(), bytes, trades == 0)
        }
        Kind::Img => {
            let audit = audit_hishf_img_file(raw)?;
            source["unique_valid_times"] = json!(audit.ranges.len());
            let mut records = Vec::with_capacity(audit.records.len());
            let mut issues = Vec::new();
            for r in audit.records {
                if !r.snapshot.code.is_empty() && r.snapshot.code != sym.code8[2..] && r.snapshot.code != sym.code8 {
                    return Err(format!("wrong snapshot symbol: {}", r.snapshot.code).into());
                }
                if !matches!(r.time_status, "explicit" | "inherited") || !r.snapshot.invalid_fields.is_empty() {
                    issues.push(json!({"record_index": r.record_index, "raw_time": r.raw_time,
                        "time_status": r.time_status, "non_contiguous": r.non_contiguous,
                        "invalid_fields": r.snapshot.invalid_fields}));
                }
                records.push(r.snapshot);
            }
            source["issues"] = json!(issues);
            let bytes = write_img(path, date, &sym.symbol, &records, &source)?;
            (records.len(), bytes, false)
        }
    };
    let status = if n == 0 { "empty" } else if no_trades { "no_trades" } else { "ok" };
    let error = (n == 0).then(|| "empty source container".to_string());
    Ok(KindOutcome { status, records: n as u64, bytes, error })
}

async fn collect_kind(
    session: &mut Option<HishfSession>,
    config: &HishfConfig,
    kind: Kind,
    sym: &Symbol,
    date: u32,
    root: &Path,
    force: bool,
    retries: usize,
) -> KindOutcome {
    let path = output_path(root, date, kind, &sym.symbol);
    if !force && path.is_file() && fs::metadata(&path).map(|m| m.len() > 16).unwrap_or(false) {
        return KindOutcome {
            status: "skipped",
            records: 0,
            bytes: fs::metadata(&path).map(|m| m.len()).unwrap_or(0),
            error: None,
        };
    }
    if let Some(parent) = path.parent() {
        if let Err(e) = fs::create_dir_all(parent) {
            return KindOutcome {
                status: "error",
                records: 0,
                bytes: 0,
                error: Some(format!("mkdir {}: {e}", parent.display())),
            };
        }
    }
    let hf_kind = match kind { Kind::Tck => HishfKind::Tick, Kind::Img => HishfKind::Image };
    match fetch_file(session, config, sym, date, hf_kind, retries).await {
        Ok((source, raw)) => decode_and_write(&path, date, sym, kind, &raw, source)
            .unwrap_or_else(|e| KindOutcome {
                status: if e.is::<std::io::Error>() { "error" } else { "decode_error" },
                records: 0, bytes: 0, error: Some(e.to_string()),
            }),
        Err(e) => KindOutcome {
            status: if e.starts_with("missing:") { "missing" } else { "error" },
            records: 0, bytes: 0, error: Some(e),
        },
    }
}

async fn run_l2(args: L2Args) -> AnyResult<()> {
    let credentials = L2Credentials::from_directory(&args.credentials)?;
    credentials.validate()?;
    let mut base_config = HishfConfig::default().with_credentials(&credentials);
    base_config.connect_timeout = Duration::from_millis(args.timeout_ms);
    base_config.io_timeout = Duration::from_millis(args.timeout_ms);
    if let Some(hosts) = &args.hosts {
        base_config.hosts = HishfConfig::parse_hosts(hosts);
    }

    let dt_dir = args.out_root.join(format!("dt={}", args.date));
    fs::create_dir_all(dt_dir.join("tck"))?;
    fs::create_dir_all(dt_dir.join("img"))?;

    let total = args.codes.len();
    let queue = Arc::new(Mutex::new(VecDeque::from(args.codes.clone())));
    let results: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
    let done = Arc::new(AtomicUsize::new(0));
    let started = Instant::now();
    let args = Arc::new(args);

    let mut handles = Vec::new();
    for worker_id in 0..args.workers {
        let queue = Arc::clone(&queue);
        let results = Arc::clone(&results);
        let done = Arc::clone(&done);
        let args = Arc::clone(&args);
        let config = base_config.clone();
        handles.push(tokio::spawn(async move {
            let mut session: Option<HishfSession> = None;
            loop {
                let item = {
                    let mut guard = queue.lock().expect("queue lock");
                    guard.pop_front()
                };
                let Some(sym) = item else { break };
                let t0 = Instant::now();
                let mut kind_results = serde_json::Map::new();
                let mut errors = Vec::new();
                let mut ok_count = 0usize;
                let mut skipped_count = 0usize;
                for kind in &args.kinds {
                    let outcome = collect_kind(
                        &mut session,
                        &config,
                        *kind,
                        &sym,
                        args.date,
                        &args.out_root,
                        args.force,
                        args.retries,
                    )
                    .await;
                    match outcome.status {
                        "ok" | "no_trades" => ok_count += 1,
                        "skipped" => skipped_count += 1,
                        _ => {}
                    }
                    if let Some(err) = &outcome.error {
                        errors.push(format!("{}: {}", kind.as_str(), err));
                    }
                    kind_results.insert(
                        kind.as_str().to_string(),
                        json!({
                            "status": outcome.status,
                            "records": outcome.records,
                            "bytes": outcome.bytes,
                            "error": outcome.error,
                        }),
                    );
                }
                let status = if errors.is_empty() {
                    if ok_count == 0 && skipped_count == args.kinds.len() {
                        "skipped"
                    } else {
                        "ok"
                    }
                } else if ok_count + skipped_count > 0 {
                    "partial"
                } else {
                    "failed"
                };
                let record = json!({
                    "date": args.date,
                    "symbol": sym.symbol,
                    "code8": sym.code8,
                    "status": status,
                    "elapsed_ms": t0.elapsed().as_millis() as u64,
                    "worker": worker_id,
                    "kinds": Value::Object(kind_results),
                    "errors": errors,
                });
                results.lock().expect("results lock").push(record);
                let finished = done.fetch_add(1, Ordering::SeqCst) + 1;
                if finished % args.progress_every == 0 || finished == total {
                    eprintln!(
                        "[progress] {finished}/{total} symbols done, elapsed {:.1}s",
                        started.elapsed().as_secs_f64()
                    );
                }
                if args.delay_ms > 0 {
                    tokio::time::sleep(Duration::from_millis(args.delay_ms)).await;
                }
            }
        }));
    }
    for h in handles {
        h.await.map_err(|e| format!("worker join error: {e}"))?;
    }

    let records = results.lock().expect("results lock").clone();
    let manifest_path = dt_dir.join("manifest.jsonl");
    // Merge with any existing manifest so partial/resume runs don't lose previous results.
    let mut merged: BTreeMap<String, Value> = BTreeMap::new();
    if let Ok(existing) = fs::read_to_string(&manifest_path) {
        for line in existing.lines() {
            if let Ok(old) = serde_json::from_str::<Value>(line) {
                if let Some(sym) = old.get("symbol").and_then(Value::as_str) {
                    merged.insert(sym.to_string(), old);
                }
            }
        }
    }
    for rec in &records {
        let Some(sym) = rec.get("symbol").and_then(Value::as_str) else {
            continue;
        };
        let merged_rec = match merged.get(sym).cloned() {
            None => rec.clone(),
            Some(old) => {
                let mut kinds = old
                    .get("kinds")
                    .and_then(Value::as_object)
                    .cloned()
                    .unwrap_or_default();
                if let Some(new_kinds) = rec.get("kinds").and_then(Value::as_object) {
                    for (k, v) in new_kinds {
                        let new_status = v.get("status").and_then(Value::as_str);
                        if new_status != Some("skipped") || !kinds.contains_key(k) {
                            kinds.insert(k.clone(), v.clone());
                        }
                    }
                }
                let has_err = kinds
                    .values()
                    .any(|v| matches!(v.get("status").and_then(Value::as_str), Some("error" | "empty" | "missing" | "decode_error")));
                let any_ok = kinds
                    .values()
                    .any(|v| matches!(v.get("status").and_then(Value::as_str), Some("ok" | "no_trades")));
                let status = if has_err {
                    if any_ok {
                        "partial"
                    } else {
                        "failed"
                    }
                } else if any_ok {
                    "ok"
                } else {
                    "skipped"
                };
                let mut obj = rec.as_object().cloned().unwrap_or_default();
                obj.insert("kinds".to_string(), Value::Object(kinds));
                obj.insert("status".to_string(), json!(status));
                if status == "skipped" {
                    if let Some(old_elapsed) = old.get("elapsed_ms") {
                        obj.insert("elapsed_ms".to_string(), old_elapsed.clone());
                    }
                    if let Some(old_worker) = old.get("worker") {
                        obj.insert("worker".to_string(), old_worker.clone());
                    }
                }
                Value::Object(obj)
            }
        };
        merged.insert(sym.to_string(), merged_rec);
    }
    let mut manifest = File::create(&manifest_path)?;
    for rec in merged.values() {
        writeln!(manifest, "{}", serde_json::to_string(rec)?)?;
    }
    manifest.flush()?;

    let mut summary = serde_json::Map::new();
    let mut status_counts = serde_json::Map::new();
    let mut manifest_status_counts = serde_json::Map::new();
    let mut kind_ok = serde_json::Map::new();
    let mut kind_records = serde_json::Map::new();
    for kind in &args.kinds {
        kind_ok.insert(kind.as_str().to_string(), json!(0));
        kind_records.insert(kind.as_str().to_string(), json!(0));
    }
    for rec in merged.values() {
        let status = rec.get("status").and_then(Value::as_str).unwrap_or("unknown");
        let count = manifest_status_counts
            .get(status)
            .and_then(Value::as_u64)
            .unwrap_or(0);
        manifest_status_counts.insert(status.to_string(), json!(count + 1));
    }
    for rec in &records {
        let status = rec.get("status").and_then(Value::as_str).unwrap_or("unknown");
        let count = status_counts
            .get(status)
            .and_then(Value::as_u64)
            .unwrap_or(0);
        status_counts.insert(status.to_string(), json!(count + 1));
        if let Some(kinds) = rec.get("kinds").and_then(Value::as_object) {
            for (name, value) in kinds {
                if matches!(value.get("status").and_then(Value::as_str), Some("ok" | "no_trades")) {
                    let cur = kind_ok.get(name).and_then(Value::as_u64).unwrap_or(0);
                    kind_ok.insert(name.clone(), json!(cur + 1));
                    let cur_records = kind_records.get(name).and_then(Value::as_u64).unwrap_or(0);
                    let n = value.get("records").and_then(Value::as_u64).unwrap_or(0);
                    kind_records.insert(name.clone(), json!(cur_records + n));
                }
            }
        }
    }
    summary.insert("date".to_string(), json!(args.date));
    summary.insert("symbols_total".to_string(), json!(total));
    summary.insert("manifest_symbols".to_string(), json!(merged.len()));
    summary.insert("workers".to_string(), json!(args.workers));
    summary.insert("kinds".to_string(), json!(args.kinds.iter().map(|k| k.as_str()).collect::<Vec<_>>()));
    summary.insert("status_counts".to_string(), Value::Object(status_counts));
    summary.insert("manifest_status_counts".to_string(), Value::Object(manifest_status_counts));
    summary.insert("kind_ok_symbols".to_string(), Value::Object(kind_ok));
    summary.insert("kind_records".to_string(), Value::Object(kind_records));
    summary.insert(
        "elapsed_ms".to_string(),
        json!(started.elapsed().as_millis() as u64),
    );
    summary.insert("manifest".to_string(), json!(manifest_path.display().to_string()));
    let summary_path = dt_dir.join("summary.json");
    fs::write(&summary_path, serde_json::to_vec_pretty(&Value::Object(summary))?)?;

    let failed = records
        .iter()
        .filter(|r| matches!(r.get("status").and_then(Value::as_str), Some("partial" | "failed")))
        .count();
    println!(
        "done: symbols={total} failed={failed} elapsed={:.1}s manifest={}",
        started.elapsed().as_secs_f64(),
        manifest_path.display()
    );
    if failed > 0 {
        return Err(format!("{failed} symbols failed/partial, see manifest").into());
    }
    Ok(())
}

fn replay_file(args: &[String]) -> AnyResult<()> {
    let [day, symbol, input, output] = args else {
        return Err("expected replay YYYYMMDD SYMBOL FILE.img|FILE.tck OUT_ROOT".into());
    };
    let date = parse_date(day)?;
    let sym = normalize_symbol(symbol)?;
    let kind = match Path::new(input).extension().and_then(|s| s.to_str()) {
        Some("img") => Kind::Img,
        Some("tck") => Kind::Tck,
        _ => return Err("expected a .tck or .img container".into()),
    };
    let path = output_path(Path::new(output), date, kind, &sym.symbol);
    if path.exists() {
        return Err(format!("output exists: {}", path.display()).into());
    }
    let raw = fs::read(input)?;
    let source = json!({"size": raw.len(), "offline": true});
    fs::create_dir_all(path.parent().ok_or("invalid output path")?)?;
    let result = decode_and_write(&path, date, &sym, kind, &raw, source)?;
    if let Some(error) = result.error {
        return Err(error.into());
    }
    println!("{} records={} file={}", result.status, result.records, path.display());
    Ok(())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" || args[0] == "help" {
        print_usage();
        return;
    }
    let result: AnyResult<()> = match args[0].as_str() {
        "replay" => replay_file(&args[1..]),
        "l2" => match parse_l2_args(&args[1..]) {
            Ok(parsed) => {
                let rt = tokio::runtime::Builder::new_multi_thread()
                    .enable_all()
                    .build();
                match rt {
                    Ok(rt) => rt.block_on(run_l2(parsed)),
                    Err(e) => Err(format!("runtime init failed: {e}").into()),
                }
            }
            Err(e) => Err(e),
        },
        other => Err(format!("unknown subcommand {other:?} (try --help)").into()),
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offline_img_keeps_odd_lots_and_valid_zero() -> AnyResult<()> {
        use flate2::{read::GzDecoder, write::ZlibEncoder};
        use std::io::Read;

        let data = b"01000001\x020T93000\x0230165\x02500\x030T93000\x0231400.000";
        let mut encoder = ZlibEncoder::new(Vec::new(), Compression::fast());
        encoder.write_all(data)?;
        let compressed = encoder.finish()?;
        let mut input = 3u64.to_le_bytes().to_vec();
        input.extend_from_slice(&(compressed.len() as u64).to_le_bytes());
        input.extend_from_slice(&(data.len() as u64).to_le_bytes());
        input.extend_from_slice(&compressed);
        let dest = std::env::temp_dir().join(format!("qm-img-{}.bin.gz", std::process::id()));
        let sym = normalize_symbol("000001.SZ")?;
        let outcome = decode_and_write(&dest, 20261221, &sym, Kind::Img, &input, json!({}))?;
        let raw = fs::read(&dest)?;
        fs::remove_file(&dest)?;
        assert_eq!(outcome.records, 2);
        let mut decoded = Vec::new();
        GzDecoder::new(raw.as_slice()).read_to_end(&mut decoded)?;
        let start = 12 + u32::from_le_bytes(decoded[8..12].try_into()?) as usize;
        let header: Value = serde_json::from_slice(&decoded[12..start])?;
        assert_eq!(header["version"], 2);
        assert_eq!(header["source"]["unique_valid_times"], 1);
        let data = &decoded[start..];
        let extras = &data[data.len() - 2 * (160 + 20 + 4)..];
        assert_eq!(u64::from_le_bytes(extras[..8].try_into()?), 165);
        assert_eq!(u64::from_le_bytes(extras[88..96].try_into()?), 400);
        assert_eq!(&extras[340..342], &[1, 0]);
        Ok(())
    }

    #[test]
    fn normalizes_symbols() {
        let a = normalize_symbol("600519.SH").unwrap();
        assert_eq!(a.code8, "sh600519");
        assert_eq!(a.symbol, "600519.SH");
        let b = normalize_symbol("sz000001").unwrap();
        assert_eq!(b.code8, "sz000001");
        assert_eq!(b.symbol, "000001.SZ");
        let c = normalize_symbol("920001").unwrap();
        assert_eq!(c.code8, "bj920001");
        assert_eq!(c.symbol, "920001.BJ");
        assert!(normalize_symbol("123").is_err());
    }

    #[test]
    fn parses_date() {
        assert_eq!(parse_date("20261221").unwrap(), 20_261_221);
        assert_eq!(parse_date("2026-12-21").unwrap(), 20_261_221);
        assert!(parse_date("20261301").is_err());
        assert!(parse_date("20260229").is_err());
        assert!(parse_date("20240229").is_ok());
    }
}
