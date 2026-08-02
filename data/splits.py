"""Split LAAT cases into ID / IE / SEC / CC splits (Sec. 5.1).

ID  random case hold-out.
IE  two held-out inflow directions, each bracketed by trained neighbours
    22.5 deg away: directional *interpolation*.
SEC one contiguous 90 deg sector held out: the extrapolation diagnostic, whose
    sector centre is 45 deg from the nearest trained direction.
CC  cross-city hold-out.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Literal, Sequence

SplitKind = Literal["ID", "IE", "CC", "SEC"]

# Held-out inflow directions of the IE split. They are two of the 16 directions
# that exist as separate CFD solves at 22.5 deg spacing, so each held-out
# direction is *bracketed* in the training set (67.5/112.5 and 247.5/292.5).
# The split is therefore directional interpolation, not extrapolation; see
# SPLIT_LABELS for the wording tables and captions must use.
IE_HELD_OUT_DIRECTIONS = (90.0, 270.0)

# Angular spacing of the solved inflow directions (16 solves over 360 deg).
DIRECTION_STEP_DEG = 22.5

# The SEC split holds out one contiguous 90 deg sector of inflow direction,
# named by its two bounding *trained* directions. Everything strictly inside is
# test: with the bounds at 45 and 135 deg that is 67.5, 90 and 112.5 deg, so
# the centre of the sector has no trained direction closer than 45 deg, against
# 22.5 deg for every IE test case. This is the extrapolation diagnostic IE is
# not; reported next to the IE number it separates "interpolates between
# neighbouring solves" from "generalises to an unseen sector".
SEC_SECTOR_DEG = (45.0, 135.0)

SPLIT_LABELS = {
    "ID": "ID (random case hold-out, in-distribution)",
    "IE": "IE (held-out inflow directions 90/270 deg, directional interpolation)",
    "CC": "CC (cross-city hold-out)",
    "SEC": (f"SEC (held-out contiguous {SEC_SECTOR_DEG[1] - SEC_SECTOR_DEG[0]:g} deg "
            f"sector, directions strictly between {SEC_SECTOR_DEG[0]:g} and "
            f"{SEC_SECTOR_DEG[1]:g} deg; directional extrapolation, nearest trained "
            f"direction {(SEC_SECTOR_DEG[1] - SEC_SECTOR_DEG[0]) / 2:g} deg from the "
            f"sector centre)"),
    # Task 4 only. Its label is a property of a (city, inflow slot) group and
    # is shared byte for byte by the slot's 16 sibling directions, so a
    # direction hold-out would leave every test query's answer vector in the
    # training set. SO holds out whole slots instead; see data/task4_dataset.py.
    "SO": "SO (slot hold-out: whole (city, inflow slot) groups held out, Task 4)",
}

# Splits a task once ran and must never publish again, task -> {split: reason}.
# Result trees produced before a split was retired are still on disk (and in
# ``revision/results/``), so the table generators consult this to refuse them by
# name rather than tabulating them as if they were current. Keyed by both the
# integer task number the runners use and the "task4" directory name the
# result trees use; ``retired_split_reason`` accepts either.
RETIRED_SPLITS = {
    4: {"IE": ("the Task 4 label is a property of a (city, inflow slot) group "
               "and is shared byte for byte by the slot's 16 sibling "
               "directions, so a direction hold-out leaves every test query's "
               "answer vector in the training set. Use SO (slot hold-out); "
               "see data/task4_dataset.split_indices")},
}


def retired_split_reason(task, split: str) -> str:
    """Why ``split`` is retired for ``task``, or "" if it is still valid.

    ``task`` may be the integer 4 or the string "task4"/"4".
    """
    key = task
    if isinstance(task, str):
        s = task.lower()
        s = s[4:] if s.startswith("task") else s
        try:
            key = int(s)
        except ValueError:
            return ""
    return RETIRED_SPLITS.get(key, {}).get(str(split).upper(), "")


def sector_directions(sector: tuple[float, float] = SEC_SECTOR_DEG,
                      step: float = DIRECTION_STEP_DEG) -> tuple[float, ...]:
    """Solved directions strictly inside a sector, walking clockwise from its start.

    The bounds are excluded on purpose: they are the nearest *trained*
    directions of the SEC split, and holding them out as well would only move
    the boundary outwards while still leaving a trained direction 22.5 deg from
    the outermost test direction. Works across the 0/360 seam, so a sector such
    as (315, 45) is three directions and not an empty set.
    """
    lo = float(sector[0])
    span = (float(sector[1]) - lo) % 360.0
    n = int(round(span / step))
    return tuple(round((lo + step * k) % 360.0, 4) for k in range(1, n))


def in_sector(direction: float, sector: tuple[float, float] = SEC_SECTOR_DEG) -> bool:
    """Is ``direction`` strictly inside the sector (seam included, bounds not)."""
    lo = float(sector[0])
    span = (float(sector[1]) - lo) % 360.0
    off = (float(direction) - lo) % 360.0
    return 1e-9 < off < span - 1e-9


def split_label(kind: str, held_out_city: str = "") -> str:
    """Human-readable split name for tables, captions and provenance records.

    The IE label spells out that the held-out directions sit *between* trained
    directions. The code used to call this split "inflow extrapolation", which
    overstates it: at 22.5 deg spacing every held-out direction has trained
    neighbours 22.5 deg away over identical geometry. SEC is the split that
    does hold out a direction band wide enough to call extrapolation.
    """
    label = SPLIT_LABELS.get(kind, kind)
    if kind == "CC" and held_out_city:
        label = f"CC (cross-city hold-out, test city {held_out_city})"
    return label


def group_key(case: dict) -> tuple[str, float, float]:
    """Grouping key for split assignment: (city, wind_speed, wind_direction).

    The u06 / u06_summer / u06_winter solves of one angle share this key. They
    are three different targets behind the *same* network input (mask + speed +
    sin/cos of direction), so letting a seasonal sibling straddle the train/val
    boundary makes the validation loss that selects best.pt a memorisation
    score. Whole groups are assigned to one side instead.
    """
    return (str(case.get("city", "")).lower(),
            float(case["wind_speed"]),
            float(case["wind_direction"]))


def _load_cases(index_path: Path) -> list[dict]:
    with Path(index_path).open() as f:
        idx = json.load(f)
    return idx["cases"]


def _units(cases: Sequence[dict], group_seasonal: bool) -> list[list[int]]:
    """Indivisible assignment units, in first-appearance order.

    With ``group_seasonal=False`` every unit holds exactly one case, which
    reproduces the pre-grouping splits bit for bit (same RNG call sequence,
    same boundaries).
    """
    if not group_seasonal:
        return [[i] for i in range(len(cases))]
    order: list[tuple[str, float, float]] = []
    by_key: dict[tuple[str, float, float], list[int]] = {}
    for i, c in enumerate(cases):
        k = group_key(c)
        if k not in by_key:
            by_key[k] = []
            order.append(k)
        by_key[k].append(i)
    return [by_key[k] for k in order]


def split_cases(index_path: Path, kind: SplitKind, held_out_city: str = "", seed: int = 0,
                group_seasonal: bool = True) -> dict[str, list[int]]:
    """Return {'train': [...], 'val': [...], 'test': [...]} of case indices.

    ``group_seasonal`` (default on) assigns whole (city, wind_speed,
    wind_direction) groups to one side, so the seasonal siblings of a case can
    never sit on the other side of a split boundary. See ``group_key``.
    """
    cases = _load_cases(index_path)
    rng = random.Random(seed)
    units = _units(cases, group_seasonal)

    if kind == "ID":
        # Three buckets cannot all be filled from fewer than three indivisible
        # units, and a silently empty bucket is what this guard exists to stop,
        # so say it rather than return one.
        if len(units) < 3:
            raise ValueError(
                f"ID split over {index_path} has only {len(units)} indivisible "
                f"assignment unit(s) ({len(cases)} case(s) grouped by "
                f"(city, speed, direction)), so train/val/test cannot all be "
                f"non-empty. Use an index with at least 3 distinct conditions, "
                f"or pass group_seasonal=False if the siblings really are "
                f"independent samples.")
        order = list(range(len(units)))
        rng.shuffle(order)
        n = len(cases)
        b1, b2 = int(0.70 * n), int(0.85 * n)
        train_u, val_u, test_u, cum = [], [], [], 0
        for u in order:
            # A unit that straddles a boundary lands wholly in the earlier
            # bucket; with single-case units this is the old ids[:int(0.70*n)].
            bucket = train_u if cum < b1 else (val_u if cum < b2 else test_u)
            bucket.append(u)
            cum += len(units[u])
        # Groups are indivisible, so a coarse index can leave val or test empty;
        # an empty val silently disables best.pt selection and an empty test
        # reports metrics over nothing. Donate a unit from whichever bucket has
        # one to spare (usually train, but one fat group plus two singletons
        # leaves train with a single unit and test with two). Popping draws no
        # random number, so the legacy call sequence stays intact.
        for bucket in (val_u, test_u):
            if bucket:
                continue
            donor = max((b for b in (train_u, test_u, val_u) if b is not bucket),
                        key=len)
            if len(donor) > 1:
                bucket.append(donor.pop())
        if not val_u or not test_u:                    # invariant, not a hope
            raise ValueError(
                f"ID split over {index_path} left "
                f"{'val' if not val_u else 'test'} empty with {len(units)} "
                f"assignment units; this is a bug in the donation loop above.")
    elif kind == "IE":
        # IE = held-out inflow directions {90, 270} deg across ALL
        # wind_speed x scenario combinations (18 of 144 Shanghai v2 cases).
        # Val is carved from the remaining train pool at p=0.15, by group.
        train_u, val_u, test_u = [], [], []
        for u, members in enumerate(units):
            if float(cases[members[0]]["wind_direction"]) in set(IE_HELD_OUT_DIRECTIONS):
                test_u.append(u)
            else:
                (val_u if rng.random() < 0.15 else train_u).append(u)
        # Guarantee at least 2 val cases
        while sum(len(units[u]) for u in val_u) < 2 and len(train_u) > 2:
            val_u.append(train_u.pop(rng.randrange(len(train_u))))
    elif kind == "SEC":
        # SEC = one contiguous 90 deg sector held out, i.e. five consecutive
        # solved directions. Same machinery as IE, different test set: the
        # point of the split is that the sector centre has no trained direction
        # within 45 deg, so a model cannot interpolate its way across it. See
        # SEC_SECTOR_DEG and SPLIT_LABELS.
        train_u, val_u, test_u = [], [], []
        for u, members in enumerate(units):
            if in_sector(float(cases[members[0]]["wind_direction"]), SEC_SECTOR_DEG):
                test_u.append(u)
            else:
                (val_u if rng.random() < 0.15 else train_u).append(u)
        if not test_u:
            raise ValueError(
                f"SEC split found no case inside the {SEC_SECTOR_DEG[0]:g} to "
                f"{SEC_SECTOR_DEG[1]:g} deg sector in {index_path}; the test set "
                f"would be empty. Directions present: "
                f"{sorted({float(c['wind_direction']) for c in cases})}")
        # Guarantee at least 2 val cases
        while sum(len(units[u]) for u in val_u) < 2 and len(train_u) > 2:
            val_u.append(train_u.pop(rng.randrange(len(train_u))))
    elif kind == "CC":
        assert held_out_city, "CC split requires held_out_city"
        train_u, val_u, test_u = [], [], []
        for u, members in enumerate(units):
            if str(cases[members[0]]["city"]).lower() == held_out_city.lower():
                test_u.append(u)
            else:
                (val_u if rng.random() < 0.15 else train_u).append(u)
    else:
        raise ValueError(f"Unknown split kind: {kind}")

    out = {}
    for name, us in (("train", train_u), ("val", val_u), ("test", test_u)):
        out[name] = [i for u in us for i in units[u]]
    return out


def n_effective_conditions(cases: Sequence[dict], indices: Sequence[int]) -> int:
    """Distinct (city, speed, direction) conditions behind a set of cases.

    The 18 IE test cases rest on 6 independent flow conditions (city, speed,
    direction): the seasonal siblings of one direction share a solve
    configuration and are not independent samples, so a +/- std quoted over 18
    cases has 6 conditions behind it. Since cluster G wired
    ``sample['scenario_onehot']`` into ``build_input``, the siblings do present
    distinct *network inputs*, which is why the reason is stated in terms of
    the flow condition and not the input tensor. G8's split table reports this
    next to the case count.
    """
    return len({group_key(cases[i]) for i in indices})


def split_report(index_path: Path, splits: dict[str, list[int]], kind: str = "",
                 held_out_city: str = "") -> dict:
    """Split sizes plus the leakage diagnostics G8's protocol table needs."""
    cases = _load_cases(index_path)
    train_groups = {group_key(cases[i]) for i in splits.get("train", [])}
    rep = {
        "kind": kind,
        "label": split_label(kind, held_out_city),
        "held_out_city": held_out_city,
        "n_cases": len(cases),
        "sizes": {k: len(v) for k, v in splits.items()},
        "n_effective_conditions": {
            k: n_effective_conditions(cases, v) for k, v in splits.items()
        },
        # Cases sharing a (city, speed, direction) group with a training case,
        # i.e. an identical network input seen during training.
        "n_group_straddle": {
            k: sum(1 for i in v if group_key(cases[i]) in train_groups)
            for k, v in splits.items() if k != "train"
        },
    }
    return rep


def assert_cc_index(index_path: Path, held_out_city: str) -> list[str]:
    """Fail before training if a CC index would leak the held-out city.

    ``merge_indices.py`` records which cities the normalisation statistics were
    computed over. Nothing used to check it, so a CC run could normalise with
    the held-out city's own mean and variance, undercutting the generalisation
    claim the split exists to test. Returns the training cities on success.
    """
    p = Path(index_path)
    with p.open() as f:
        idx = json.load(f)
    cities = idx.get("norm_stats_cities")
    if not cities:
        raise ValueError(
            f"CC split needs an index carrying 'norm_stats_cities', but {p} has none. "
            f"Build it with:\n"
            f"  python data/merge_indices.py --out <merged>.json --index <city1>.json "
            f"--index <city2>.json --stats-cities <training cities>")
    if held_out_city and held_out_city.lower() in {str(c).lower() for c in cities}:
        raise ValueError(
            f"CC split holds out '{held_out_city}' but {p} computed norm_stats over "
            f"{sorted(cities)}, which includes it. Rebuild with "
            f"--stats-cities {','.join(c for c in cities if str(c).lower() != held_out_city.lower())}")
    present = {str(c.get('city', '')).lower() for c in idx.get("cases", [])}
    if held_out_city and held_out_city.lower() not in present:
        raise ValueError(
            f"CC split holds out '{held_out_city}' but {p} contains no case from it "
            f"(cities present: {sorted(present)}); the test set would be empty.")
    return [str(c) for c in cities]


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--kind", choices=["ID", "IE", "CC", "SEC"], required=True)
    ap.add_argument("--held-out-city", default="")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-group-seasonal", action="store_true",
                    help="legacy per-case assignment; lets seasonal siblings straddle")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sp = split_cases(a.index, a.kind, a.held_out_city, a.seed,
                     group_seasonal=not a.no_group_seasonal)
    rep = split_report(a.index, sp, a.kind, a.held_out_city)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w") as f:
        json.dump({**sp, "meta": rep}, f, indent=2)
    print(json.dumps(rep, indent=2))
