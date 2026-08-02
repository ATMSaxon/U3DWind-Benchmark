r"""Stage everything the A800 box needs for Task 1, in one directory, one transfer.

The link between hkust-server and the A800 host measures 11.2 MB/s, so the full
55 GB Shanghai corpus would take 1.3 hours. Task 1 only ever reads a centred
384 x 384 x 31 window (see data/crop_for_task1.py), which is 13 percent of each
file, so the shipped corpus is about 8 GB per city and the transfer drops to
roughly 12 minutes per city.

Everything lands under one root so the receiving side is a single ``scp -r``
and therefore a single password prompt.

Indices are rewritten to Linux paths but keep their original ``norm_stats``,
which was computed on the full fields and is applied after cropping. Runs on
the shipped corpus are therefore numerically identical to runs on hkust-server,
and the two sets of results can go into the same table.
"""
from __future__ import annotations

import argparse
import json
import shutil
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from crop_for_task1 import crop_one

CODE_SKIP = {"__pycache__", ".git", "runs", "runs_ie144", "logs", ".ipynb_checkpoints"}


def crop_from_index(index_path: Path, city: str, out_root: Path, workers: int) -> int:
    """Crop every case the INDEX lists for ``city``, one flat file per case_id.

    The old ``crop_city`` globbed a bench directory, which broke the moment
    unify_lattice redirected 18 index entries into ``*_bench_unified``: the
    glob cropped the stale originals and the index rewrite then rejected the
    unified paths. Driving off the index makes the shipped corpus exactly the
    corpus the benchmark reads, wherever its files live, and the flat
    ``<case_id>.nc`` layout removes the sub-path bookkeeping entirely
    (case_id is unique and namespaced, unlike raw basenames).
    """
    idx = json.loads(index_path.read_text())
    cases = [c for c in idx["cases"] if str(c.get("city", "")) == city]
    print(f"[stage] cropping {len(cases)} indexed cases for {city}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(crop_one, Path(c["path"]), out_root / f"{c['case_id']}.nc")
                for c in cases]
        for i, fut in enumerate(as_completed(futs), 1):
            fut.result()
            if i % 25 == 0 or i == len(futs):
                print(f"[stage]   {i}/{len(futs)}", flush=True)
    return len(cases)


def rewrite(src: Path, dst: Path, prefix_by_city: dict[str, str]) -> None:
    """Point an index at the shipped flat copy: ``<prefix>/<case_id>.nc``."""
    idx = json.loads(src.read_text())
    for c in idx["cases"]:
        city = str(c.get("city", ""))
        pref = prefix_by_city.get(city)
        if pref is None:
            raise SystemExit(f"no target prefix for city {city!r} in {src}")
        cid = c["case_id"]
        if not cid.startswith(f"{city}_"):
            cid = f"{city}_{cid}"          # per-city indices carry bare ids
        c["path"] = f"{pref.rstrip('/')}/{cid}.nc"
        c.pop("path_fullres", None)
    idx["cropped_for_task1"] = True
    idx["norm_stats_note"] = ("computed on the FULL fields and applied after cropping; "
                              "kept verbatim so results match the hkust-server runs")
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(idx, indent=2))
    per = {}
    for c in idx["cases"]:
        per[c["city"]] = per.get(c["city"], 0) + 1
    print(f"[stage] wrote {dst.name}: {len(idx['cases'])} cases {per}", flush=True)


def copy_code(code_root: Path, dst: Path) -> None:
    def ignore(d, names):
        return [n for n in names if n in CODE_SKIP or n.endswith(".pyc")]
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(code_root, dst, ignore=ignore)
    n = sum(1 for _ in dst.rglob("*.py"))
    print(f"[stage] copied code tree ({n} .py files)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--ship-root", type=Path, required=True)
    ap.add_argument("--target-root", type=str, required=True,
                    help="where the tree will live on the A800, e.g. /home/yinuochen/laat")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cities", default="Shanghai,HongKong",
                    help="which cities to crop. Indices are always rewritten in "
                         "full, so a city already shipped can be skipped here "
                         "without invalidating the index.")
    ap.add_argument("--skip-code", action="store_true")
    a = ap.parse_args()

    b, ship = a.bench_root, a.ship_root
    tgt = a.target_root.rstrip("/")
    ship.mkdir(parents=True, exist_ok=True)
    want = {c.strip() for c in a.cities.split(",") if c.strip()}

    merged = b / "cache" / "sh_hk_index.json"
    # Both cities crop from the MERGED index so filenames carry the merged,
    # namespaced case_ids. Cropping Shanghai from its per-city index wrote
    # bare u03_* names while the merged rewrite pointed at Shanghai_u03_*,
    # and all 143 Shanghai CC paths missed (2026-07-30).
    crop_src = merged if merged.exists() else b / "cache" / "shanghai_index.json"
    if "Shanghai" in want:
        crop_from_index(crop_src, "Shanghai",
                        ship / "data" / "shanghai_t1crop", a.workers)
    if "HongKong" in want and merged.exists():
        crop_from_index(merged, "HongKong",
                        ship / "data" / "hongkong_t1crop", a.workers)

    pref = {"Shanghai": f"{tgt}/data/shanghai_t1crop",
            "HongKong": f"{tgt}/data/hongkong_t1crop"}
    rewrite(b / "cache" / "shanghai_index.json",
            ship / "cache" / "shanghai_t1crop_index.json", pref)
    if merged.exists():
        rewrite(merged, ship / "cache" / "sh_hk_t1crop_index.json", pref)

    if not a.skip_code:
        copy_code(b / "code", ship / "code")

    total = sum(f.stat().st_size for f in ship.rglob("*") if f.is_file())
    print(f"[stage] ready: {total/1e9:.2f} GB under {ship}", flush=True)
    print(f"[stage] at 11.2 MB/s that is about {total/1e6/11.2/60:.0f} minutes", flush=True)


if __name__ == "__main__":
    main()
