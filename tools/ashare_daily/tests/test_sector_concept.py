"""Special TDX blocks used by independently computed L1 concept factors."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ashare_daily.sector_concept import build_sector_members  # noqa: E402


def test_only_empty_matching_boards_use_active_special_members(tmp_path):
    cache = tmp_path / "T0002/hq_cache"
    cache.mkdir(parents=True)

    def write(name, text):
        (cache / name).write_text(text, encoding="gbk")

    write(
        "tdxzs3.cfg",
        "专精特新|880735|5|1|0|专精特新\n"
        "含可转债|880524|4|1|0|含可转债\n"
        "普通板块|880555|4|1|0|普通板块\n"
        "不同名称|880556|4|1|0|不同名称\n",
    )
    write(
        "infoharbor_block.dat",
        "#FG_专精特新,0,880735,,,\n#GN_含可转债,0,880524,,,\n"
        "#GN_普通板块,1,880555,,,\n0#000001,\n#GN_旧名,0,880556,,,\n",
    )

    def pairs():
        rows = build_sector_members(tdx_root=tmp_path, tushare_root=tmp_path)
        assert rows.SectorType.eq("概念板块").all()
        return list(zip(rows.SectorCode, rows.Symbol, strict=True))

    primary = [("880555.SH", "000001.SZ")]
    assert pairs() == primary
    write(
        "spblock.dat",
        "#专精特新\n0000001\n0000001\n0000002\n2920001\n1600001\n"
        "0600000\ninvalid\n#含可转债\n1600000\n#普通板块\n1600000\n"
        "#旧名\n0000001\n#不同名称\n1600000\n#未登记\n0000001\n",
    )
    assert pairs() == primary
    write("specgpext.txt", "0|000001|a\n1|600000|b\n2|920001|c\n")
    assert pairs() == [
        ("880524.SH", "600000.SH"),
        *primary,
        ("880735.SH", "000001.SZ"),
        ("880735.SH", "920001.BJ"),
    ]
