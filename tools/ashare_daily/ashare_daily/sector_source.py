"""Prepare TDX board inputs without touching a running client's files."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from .fin_schema import cache_dir
from .sector_concept import (
    SECTOR_REL_DIR,
    _check_session,
    _source_stamps,
    concept_stamp,
)
from .tdx_local import DEFAULT_TDX_DIR

log = logging.getLogger(__name__)
_HQ = Path("T0002/hq_cache")
_DAILY = ("infoharbor_block.dat", "specgpext.txt")
_CONFIG = ("spblock.dat", "tdxzs3.cfg", "tdxzs.cfg")
_ZONE = timezone(timedelta(hours=8))
_MAX_SIZE = 8 * 1024 * 1024


def _download_zhb() -> bytes:
    from eltdx import TdxClient

    with TdxClient(timeout=5, pool_size=1) as client:
        meta = client.resources.block_meta("zhb.zip")
        if not 0 < meta.size <= _MAX_SIZE:
            raise ValueError("invalid zhb.zip length")
        data = client.resources.download_file("zhb.zip", max_bytes=meta.size + 1)
    digest = hashlib.md5(data, usedforsecurity=False).hexdigest()
    if len(data) != meta.size or digest != meta.md5.lower():
        raise ValueError("zhb.zip length or server MD5 mismatch")
    return data


def _extract_config(data: bytes, folder: Path, days: set[str]) -> None:
    """Read only known members. ZIP timestamps are local China wall time."""
    ready = {}
    with ZipFile(BytesIO(data)) as archive:
        names = archive.namelist()
        for name in _CONFIG:
            if name == "tdxzs.cfg" and name not in names:
                continue  # Optional region labels.
            if names.count(name) != 1:
                raise ValueError(f"missing or duplicate {name}")
            member = archive.getinfo(name)
            if not 0 < member.file_size <= _MAX_SIZE:
                raise ValueError(f"invalid {name} length")
            original = datetime(*member.date_time, tzinfo=_ZONE)
            if original.strftime("%Y%m%d") not in days:
                raise ValueError(f"wrong session for {name}: {original.date()}")
            # Read the entire selection and verify member CRCs before writing.
            ready[folder / name] = archive.read(member), original.timestamp()
    for path, (content, timestamp) in ready.items():
        path.write_bytes(content)
        os.utime(path, (timestamp, timestamp))


def _copy_inputs(source: Path, target: Path, stamp: dict) -> None:
    folder = target / _HQ
    folder.mkdir(parents=True)
    stamp = {**stamp, **_source_stamps(source, ("tdxhy.cfg",))}
    for name in stamp:
        shutil.copy2(source / _HQ / name, folder / name)
    if (source / "incon.dat").is_file():
        shutil.copy2(source / "incon.dat", target / "incon.dat")
    if stamp != _source_stamps(target, stamp) or stamp != _source_stamps(source, stamp):
        raise ValueError("TDX files changed while preparing board data")


def _cache_package(cached: Path, data: bytes) -> None:
    cached.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=cached.parent, delete=False) as out:
        partial = Path(out.name)
    try:
        partial.write_bytes(data)
        partial.replace(cached)
    finally:
        partial.unlink(missing_ok=True)


def _sources(primary: Path) -> Iterator[Path]:
    yield primary
    alternate = os.getenv("QM_TDX_SECTOR_ROOT", "").strip()
    if alternate:
        yield Path(alternate)
    elif primary == DEFAULT_TDX_DIR and primary.is_absolute():
        # Some installations keep the updated desktop cache under this sibling.
        yield primary.with_name("mpv")


@contextmanager
def prepare_sector_source(
    root: Path, trade_date: str | None, tdx_root: Path, *, online: bool, write: bool
) -> Iterator[Path]:
    """Use a current local source first, supplement only missing board settings.

    The network resource has no date selector. Never request it for a backfill.
    A failed supplement still allows the independent industry map to be frozen.
    """
    day = str(trade_date or "").replace("-", "")
    if len(day) != 8 or not day.isdecimal():
        yield tdx_root
        return
    for source in _sources(tdx_root):
        stamp = _source_stamps(source, _DAILY)
        previous, reason = _check_session(root, day, stamp)
        if not reason:
            break
    else:
        yield tdx_root
        return

    archived = root / SECTOR_REL_DIR / "history" / f"dt={day}.parquet"
    if archived.is_file() or not _check_session(root, day, concept_stamp(source))[1]:
        yield source
        return

    supplied = os.getenv("QM_TDX_ZHB_ZIP", "").strip()
    cached = cache_dir() / "tdx_sector" / day / "zhb.zip"
    paths = [Path(supplied)] if supplied else [source / _HQ / "zhb.zip", cached]
    with TemporaryDirectory(prefix="tdx-sector-") as tmp:
        staged = Path(tmp)
        try:
            _copy_inputs(source, staged, stamp)
            for path in paths:
                if not path.is_file():
                    continue
                try:
                    if path.stat().st_size > _MAX_SIZE:
                        raise ValueError("oversized zhb.zip")
                    _extract_config(path.read_bytes(), staged / _HQ, {day, previous})
                    break
                except (OSError, ValueError, BadZipFile) as exc:
                    log.warning("Invalid TDX board package %s: %s", path, exc)
            else:
                if (
                    not online
                    or supplied
                    or day != datetime.now(_ZONE).strftime("%Y%m%d")
                ):
                    raise FileNotFoundError("no matching TDX board package")
                data = _download_zhb()
                _extract_config(data, staged / _HQ, {day, previous})
                if write:
                    try:
                        _cache_package(cached, data)
                    except OSError as exc:
                        log.warning("Unable to cache board package: %s", exc)
        except Exception as exc:  # Keep archive statuses on transport/ZIP failures.
            log.warning("TDX board supplement unavailable for %s: %s", day, exc)
            staged = source
        yield staged
