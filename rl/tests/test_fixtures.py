"""用真实的 F12 快照做回归测试。

把 StateSnapshot.cs 采到的快照 JSON 放进 tests/fixtures/，每一份都要能编码出完整的观测，
而且不能有警告（警告说明遇到了编码表以外的东西，或者快照缺字段）。
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from oc2rl import LOOSE_SCHEMA, STATION_SCHEMA, encode

FIXTURES = sorted((Path(__file__).parent / "fixtures").glob("*.json"))


@pytest.mark.skipif(not FIXTURES, reason="tests/fixtures/ 里还没有快照")
@pytest.mark.parametrize("path", FIXTURES, ids=lambda p: p.stem)
def test_fixture_encodes_cleanly(path: Path):
    snapshot = json.loads(path.read_text(encoding="utf-8"))
    obs = encode(snapshot)
    assert obs.warnings == []
    assert obs.chef_mask.sum() == len(snapshot["chefs"])
    assert obs.order_mask.sum() == len(snapshot["orders"]["active"])
    assert obs.station_mask.sum() == snapshot["stations"]["count"]

    # 7.3 节：除了指向手上东西的目标（灭火器），每个 J、K 目标都在某一行上打了一个标记
    in_hand = {i["entityId"] for i in snapshot["items"] if i.get("heldBy") is not None}
    targets = [t for c in snapshot["chefs"] for t in (c.get("jTarget"), c.get("kTarget"))
               if t and t["entityId"] not in in_hand]
    st_flags = (
        obs.station_nums[:, STATION_SCHEMA.num_slice("j_target_flags")].sum()
        + obs.station_nums[:, STATION_SCHEMA.num_slice("k_target_flags")].sum()
    )
    loose_flags = (
        obs.loose_nums[:, LOOSE_SCHEMA.num_slice("j_target_flags")].sum()
        + obs.loose_nums[:, LOOSE_SCHEMA.num_slice("k_target_flags")].sum()
    )
    assert st_flags + loose_flags == len(targets)
