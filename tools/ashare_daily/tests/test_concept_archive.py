"""Session validation must precede the append-only merge."""

import os
import sys
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile, ZipInfo

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily import reference_update as update  # noqa: E402
from ashare_daily import sector_concept as sector  # noqa: E402
from ashare_daily import sector_source as inputs  # noqa: E402
from ashare_daily.l1 import instrument_path  # noqa: E402


@pytest.fixture
def archives(tmp_path):
    cache = tmp_path / "T0002/hq_cache"
    cache.mkdir(parents=True)
    calendar = tmp_path / "2_base_sector/trading_calendar/trading_days.parquet"
    calendar.parent.mkdir(parents=True)
    pd.DataFrame(
        {"TradingDate": ["20261218", "20261219", "20261221"], "IsTradingDay": [1, 0, 1]}
    ).to_parquet(calendar)

    def save(name, text, day=21):
        file = cache / name
        file.write_text(text, encoding="gbk")
        ts = datetime(2026, 12, day, 1, tzinfo=timezone(timedelta(hours=8))).timestamp()
        os.utime(file, (ts, ts))

    save(
        "tdxzs3.cfg",
        "昨日涨停|880863|5|1|0|昨日涨停\n专精特新|880735|5|1|0|专精特新\n含可转债|880524|4|1|0|含可转债\n",
        18,
    )
    save(
        "infoharbor_block.dat",
        "#FG_昨日涨停,1,880863,,20261218,,\n0#000001,\n#FG_专精特新,0,880735,,20261217,,\n#GN_含可转债,0,880524,,20261216,,\n",
    )
    save("spblock.dat", "#专精特新\n0000001\n#含可转债\n1600000\n", 18)
    save("specgpext.txt", "0|000001|a\n1|600000|b\n")
    return save


def _update(root, write=False):
    return update.update_sector_concept(
        root, "20261221", tdx_root=root, tushare_root=root, write=write
    )["concept_archive"]


def test_archive_uses_pristine_members_before_union(tmp_path, archives):
    path = tmp_path / sector.SECTOR_REL_DIR / "sector_members.parquet"
    path.parent.mkdir(parents=True)
    pd.DataFrame(
        [["880863.SH", "昨日涨停", "概念板块", "600000.SH"]],
        columns=sector.SECTOR_COLUMNS,
    ).to_parquet(path)
    dry = _update(tmp_path)
    assert dry["status"] == "ready" and dry["concept_pairs"] == 3
    assert not (path.parent / "history").exists()
    actual = _update(tmp_path, True)
    assert actual["status"] == "archived" and actual["sha256"] == dry["sha256"]
    dated = Path(actual["path"])
    old = dated.read_bytes()
    assert len(pd.read_parquet(dated)) == 3
    assert set(pd.read_parquet(dated).query('SectorCode == "880863.SH"').Symbol) == {
        "000001.SZ"
    }
    assert len(pd.read_parquet(path)) == 4
    archives("specgpext.txt", "0|000001|a\n")
    assert _update(tmp_path, True)["status"] == "exists"
    assert old == dated.read_bytes()


@pytest.mark.parametrize(
    ("name", "old", "new", "reason"),
    [
        ("infoharbor_block.dat", "20261218", "20261217", "yesterday_mismatch"),
        ("infoharbor_block.dat", "20261217", "20261221", "future_members"),
        ("infoharbor_block.dat", "涨停,1", "涨停,2", "partial_block"),
        ("infoharbor_block.dat", "880863", "880999", "partial_catalog"),
        ("spblock.dat", "含可转债", "空", "missing_special"),
        ("specgpext.txt", "600000", "600009", "missing_special"),
    ],
)
def test_incomplete_archive(tmp_path, archives, name, old, new, reason):
    path = tmp_path / "T0002/hq_cache" / name
    archives(name, path.read_text(encoding="gbk").replace(old, new))
    assert _update(tmp_path)["status"] == reason


@pytest.mark.parametrize(
    ("count", "date", "members", "status"),
    [
        (0, "", "", "ready"),
        (0, "20261217", "", "yesterday_mismatch"),
        (0, "", "0#000001,\n", "partial_block"),
        (1, "", "0#000001,\n", "yesterday_mismatch"),
    ],
)
def test_empty_yesterday_board(tmp_path, archives, count, date, members, status):
    cache = tmp_path / "T0002/hq_cache"
    catalog = (cache / "tdxzs3.cfg").read_text(encoding="gbk")
    blocks = (cache / "infoharbor_block.dat").read_text(encoding="gbk")
    archives("tdxzs3.cfg", catalog + "昨日突涨|880915|5|1|0|昨日突涨\n", 18)
    archives(
        "infoharbor_block.dat",
        blocks + f"#FG_昨日突涨,{count},880915,20250605,{date},,\n{members}",
    )
    assert _update(tmp_path)["status"] == status


def test_undated_empty_boards_alone_cannot_prove_session(tmp_path, archives):
    path = tmp_path / "T0002/hq_cache/infoharbor_block.dat"
    blocks = path.read_text(encoding="gbk")
    archives(
        path.name,
        blocks.replace("涨停,1,880863,,20261218,,\n0#000001,", "涨停,0,880863,,,,"),
    )
    assert _update(tmp_path)["status"] == "yesterday_mismatch"


@pytest.fixture
def split_source(tmp_path, archives, monkeypatch):
    monkeypatch.setenv("QM_FIN_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.delenv("QM_TDX_ZHB_ZIP", raising=False)
    monkeypatch.delenv("QM_TDX_SECTOR_ROOT", raising=False)
    hq = tmp_path / "T0002/hq_cache"
    members = {}
    for name in ("tdxzs3.cfg", "spblock.dat"):
        members[name] = (hq / name).read_bytes()
        (hq / name).unlink()

    def package(day=18):
        buf = BytesIO()
        with ZipFile(buf, "w") as z:
            for name, data in members.items():
                z.writestr(ZipInfo(name, (2026, 12, day, 17, 55, 0)), data)
            z.writestr("../ignored.cfg", b"must not extract")
        return buf.getvalue()

    return package


def test_offline_board_package_keeps_original_dates(
    tmp_path, split_source, monkeypatch
):
    package = tmp_path / "zhb.zip"
    package.write_bytes(split_source())
    monkeypatch.setenv("QM_TDX_ZHB_ZIP", str(package))
    monkeypatch.setenv("QM_TDX_SECTOR_ROOT", str(tmp_path))
    primary = tmp_path / "stale"
    with inputs.prepare_sector_source(
        tmp_path, "20261221", primary, online=False, write=False
    ) as staged:
        assert staged not in {primary, tmp_path}
        cache = staged / "T0002/hq_cache"
        assert not (cache.parent / "ignored.cfg").exists()
        ns = (cache / "tdxzs3.cfg").stat().st_mtime
        assert datetime.fromtimestamp(ns, inputs._ZONE).strftime("%Y%m%d") == "20261218"
    assert not staged.exists()
    result = update.update_sector_concept(
        tmp_path, "20261221", tdx_root=primary, tushare_root=tmp_path, write=False
    )
    assert result["concept_archive"]["status"] == "ready"
    assert not (tmp_path / "T0002/hq_cache/tdxzs3.cfg").exists()
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize("day", [17, 22])
def test_bad_package_keeps_industry_independent(
    tmp_path, archives, split_source, monkeypatch, day
):
    (tmp_path / "T0002/hq_cache/zhb.zip").write_bytes(split_source(day))
    monkeypatch.setattr(inputs, "_download_zhb", lambda: pytest.fail("offline"))
    archives("tdxhy.cfg", "0|000001|T1|||X500102\n1|600000|T2|||X530101\n", 18)
    _unadjusted(tmp_path, ["000001.SZ", "600000.SH"])
    result = update.update_sector_concept(
        tmp_path, "20261221", tdx_root=tmp_path, tushare_root=tmp_path, write=True
    )
    assert result["concept_archive"]["status"] == "missing_source"
    assert result["industry_archive"]["status"] == "archived"
    assert update.reference_issues({"sector_concept": result})


def test_online_package_reused_offline(tmp_path, split_source, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return cls(2026, 12, 21, 18, tzinfo=tz)

    monkeypatch.setattr(inputs, "datetime", Clock)
    monkeypatch.setattr(inputs, "_download_zhb", split_source)
    with inputs.prepare_sector_source(
        tmp_path, "20261221", tmp_path, online=True, write=True
    ) as staged:
        assert staged != tmp_path
    monkeypatch.setattr(inputs, "_download_zhb", lambda: pytest.fail("offline"))
    assert _update(tmp_path)["status"] == "ready"


@pytest.mark.parametrize(
    ("size", "digest"),
    [(2, "900150983cd24fb0d6963f7d28e17f72"), (3, "0" * 32)],
)
def test_server_package_must_match_metadata(monkeypatch, size, digest):
    class Resources:
        def block_meta(self, name):
            assert name == "zhb.zip"
            return SimpleNamespace(size=size, md5=digest)

        def download_file(self, name, *, max_bytes):
            assert name == "zhb.zip" and max_bytes == size + 1
            return b"abc"

    client = SimpleNamespace(resources=Resources())
    sdk = SimpleNamespace(TdxClient=lambda **kwargs: nullcontext(client))
    monkeypatch.setitem(sys.modules, "eltdx", sdk)
    with pytest.raises(ValueError, match="MD5 mismatch"):
        inputs._download_zhb()


def test_historical_rebuild_does_not_fetch_latest(tmp_path, split_source, monkeypatch):
    class Clock(datetime):
        @classmethod
        def now(cls, tz):
            return cls(2026, 12, 22, 18, tzinfo=tz)

    monkeypatch.setattr(inputs, "datetime", Clock)
    monkeypatch.setattr(inputs, "_download_zhb", lambda: pytest.fail("backfill"))
    with inputs.prepare_sector_source(
        tmp_path, "20261221", tmp_path, online=True, write=True
    ) as staged:
        assert staged == tmp_path


def test_existing_archive_does_not_authorize_stale_merge(tmp_path, archives):
    assert _update(tmp_path, True)["status"] == "archived"
    old = tmp_path / sector.SECTOR_REL_DIR / "sector_members.parquet"
    before = old.read_bytes()
    blocks = tmp_path / "T0002/hq_cache/infoharbor_block.dat"
    archives(
        blocks.name,
        blocks.read_text(encoding="gbk").replace("0#000001", "1#600000"),
        22,
    )
    assert _update(tmp_path, True)["status"] == "exists"
    assert old.read_bytes() == before


def test_source_cannot_be_redated(tmp_path, archives):
    archives("specgpext.txt", "0|000001|a\n1|600000|b\n", 18)
    assert _update(tmp_path)["status"] == "source_date_mismatch"


def test_replaced_during_build(tmp_path, archives, monkeypatch):
    original = update.build_sector_members

    def replace(**kwargs):
        rows = original(**kwargs)
        archives("specgpext.txt", "0|000001|new\n1|600000|b\n")
        return rows

    monkeypatch.setattr(update, "build_sector_members", replace)
    assert _update(tmp_path)["status"] == "source_changed"


def _unadjusted(root, symbols):
    path = root / "1_kline_data/daily_unadjusted/dt=20261221/data.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"symbol": symbols}).to_parquet(path)


def test_first_run_checks_unadjusted_before_backward_exists(tmp_path, archives):
    _unadjusted(tmp_path, ["000001.SZ", "600000.SH", "600009.SH"])
    assert _update(tmp_path)["status"] == "partial_universe"


def test_special_members_must_be_complete(tmp_path, archives, monkeypatch):
    archives("spblock.dat", "#专精特新\n0000001\n1600000\n#含可转债\n1600000\n", 18)
    original = update.build_sector_members

    def omit(**kwargs):
        rows = original(**kwargs)
        return rows[~(rows.SectorCode.eq("880735.SH") & rows.Symbol.eq("600000.SH"))]

    monkeypatch.setattr(update, "build_sector_members", omit)
    assert _update(tmp_path)["status"] == "partial_special"


def test_industry_map_frozen_before_post_l1_snapshot(tmp_path, archives):
    _unadjusted(tmp_path, ["000001.SZ", "600000.SH"])
    archives("tdxhy.cfg", "0|000001|T1|||X500102\n1|600000|T2|||X530101\n", 18)

    def run(write):
        result = update.update_sector_concept(
            tmp_path, "20261221", tdx_root=tmp_path, tushare_root=tmp_path, write=write
        )
        return result["industry_archive"]

    dry = run(False)
    assert dry["status"] == "ready" and not Path(dry["path"]).exists()
    info = run(True)
    path = instrument_path(tmp_path, "20261221")
    assert info["status"] == "archived" and path == Path(info["path"])
    assert pd.read_parquet(path).set_index("Symbol").rs_hycode_sim.to_dict() == {
        "000001.SZ": "X5001",
        "600000.SH": "X5301",
    }
    # A full instrument snapshot may be published after the factor pass.
    other = path.parent.parent / "history" / path.name
    other.parent.mkdir()
    pd.DataFrame({"Symbol": ["600000.SH"], "rs_hycode_sim": ["X9000"]}).to_parquet(
        other
    )
    assert run(True)["status"] == "exists"
    assert instrument_path(tmp_path, "20261221") == path
    assert instrument_path(tmp_path, "20261222") != path


def test_incomplete_or_future_industry_mapping_not_frozen(tmp_path, archives):
    def check():
        return sector.archive_industry_map(tmp_path, tmp_path, "20261221", write=True)

    codes = "0|000001|T1|||X500102\n"
    archives("tdxhy.cfg", codes, 22)
    assert check()["status"] == "source_date_mismatch"
    archives("tdxhy.cfg", codes, 18)
    assert check()["status"] == "missing_universe"
    _unadjusted(tmp_path, ["000001.SZ", "600000.SH"])
    assert check()["status"] == "partial_universe"
    assert not (tmp_path / "2_base_sector/instrument_detail/industry_history").exists()


def test_daily_report_flags_unverified_industries_even_with_valid_concepts():
    group = {"concept_archive": {"status": "archived"}}
    group["industry_archive"] = {"status": "partial_universe"}
    assert update.reference_issues({"sector_concept": group}) == {
        "sector_concept": "industry_archive: partial_universe"
    }
    group["industry_archive"]["status"] = "archived"
    assert not update.reference_issues({"sector_concept": group})
