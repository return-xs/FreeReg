"""Freeze the 36-pair diagnostic list plus 3 smoke pairs.

Composition (review 2):
- each indoor library: 12 hard (8 from the 48-pair pool_missing set + 4 from
  the prior 24-pair hard set, no duplicate), 4 controls chosen by scene from the
  48-pair baseline_success set (not by A success on the fly);
- KITTI: 4, one per drive;
- 3 extra smoke pairs (one per library) outside the 36 scoring list.

The list is written before any BUFFER-X result is seen. Its SHA256 is stored in
`pairs_36.meta.json` and must be checked by the extraction script.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent / "pairs_36.json"
META = Path(__file__).resolve().parent / "pairs_36.meta.json"


def load(path):
    return json.loads(Path(path).read_text())


def main():
    p48 = load(ROOT / "experiments/freereg_unicorrn/pairs_48_screened.json")
    hard24 = load(ROOT / "output/freereg_utonia/cache_diag_24.json")["rows"]

    by48 = {(r["ds"], r["label"]): [] for r in p48}
    for r in p48:
        by48[(r["ds"], r["label"])].append(r["key"])
    hard_keys = {r["key"] for r in hard24}

    selected = []

    def add(key, group, source):
        ds, scene, q, t = key.split("|")
        if any(x["key"] == key for x in selected):
            return False
        selected.append(dict(key=key, ds=ds, scene=scene, q=q, t=t,
                             group=group, source=source))
        return True

    # 8 pool-missing from the 48 list + 4 from the prior 24 hard list.
    for ds in ("3dmatch", "scannet"):
        got = 0
        for key in by48[(ds, "pool_missing")]:
            if add(key, "hard", "48_pool_missing"):
                got += 1
            if got == 8:
                break
        got = 0
        for key in sorted(hard_keys):
            if not key.startswith(ds + "|"):
                continue
            if add(key, "hard", "24_hard"):
                got += 1
            if got == 4:
                break

    # 4 supplement pairs per indoor library, scene-diverse, chosen by a fixed
    # sorted-key rule from the 48 list -- NOT by A/B/C success.
    for ds in ("3dmatch", "scannet"):
        seen = set()
        for rec in sorted([x for x in p48 if x["ds"] == ds], key=lambda x: x["key"]):
            scene = rec["key"].split("|")[1]
            if rec["key"] in hard_keys or rec["key"] in {x["key"] for x in selected}:
                continue
            if scene in seen:
                continue
            add(rec["key"], "control", "scene_supplement")
            seen.add(scene)
            if len(seen) == 4:
                break
        if len(seen) != 4:
            raise SystemExit("could not select 4 scene-diverse supplements for " + ds)

    # 4 KITTI, one per drive.
    drives = ["2011_09_26_drive_0005_sync", "2011_09_26_drive_0020_sync",
              "2011_09_26_drive_0079_sync", "2011_09_26_drive_0113_sync"]
    for drive in drives:
        for key in [x["key"] for x in p48 if x["ds"] == "kitti"]:
            if key.split("|")[1] == drive and add(key, "kitti", "48_kitti"):
                break
        else:
            raise SystemExit("no KITTI pair for " + drive)

    # 3 smoke pairs outside the 36.
    smoke_candidates = {
        "3dmatch": "3dmatch|sun3d-hotel_umd-maryland_hotel3|3|5",
        "scannet": "scannet|scene0224_00|4|7",
        "kitti": "kitti|2011_09_26_drive_0005_sync|21|23",
    }
    smoke = []
    for ds, key in smoke_candidates.items():
        if any(x["key"] == key for x in selected):
            raise SystemExit("smoke key overlaps scoring list: " + key)
        ds2, scene, q, t = key.split("|")
        smoke.append(dict(key=key, ds=ds2, scene=scene, q=q, t=t,
                          group="smoke", source="smoke"))

    OUT.write_text(json.dumps(selected, indent=1, ensure_ascii=False) + "\n")
    meta = dict(
        n=len(selected),
        composition={g: sum(1 for x in selected if x["group"] == g)
                     for g in ("hard", "control", "kitti")},
        sha256=hashlib.sha256(OUT.read_bytes()).hexdigest(),
        smoke=smoke,
    )
    META.write_text(json.dumps(meta, indent=1, ensure_ascii=False) + "\n")
    print(json.dumps(meta, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
