r"""Attach ``path_fullres`` (10 m archival nc) to each case of a benchmark index.

The index is built from the converted (downsampled) corpus, whose layout
mirrors the archival tree file-for-file, so the mapping is a pure root swap.
Task 2 payload generation reads ``entry["path_fullres"]`` for the label path;
everything else keeps using ``entry["path"]``.

Usage (server):
  python data\attach_fullres.py ^
      --index D:\zhoushixiong\laat_benchmarks\cache\shanghai_index.json ^
      --bench-root D:\zhoushixiong\laat_benchmarks\data\shanghai_bench ^
      --fullres-root D:\zhoushixiong\laat_v2\runs\shanghai
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=Path, required=True)
    ap.add_argument("--bench-root", type=Path, required=True)
    ap.add_argument("--fullres-root", type=Path, required=True)
    args = ap.parse_args()

    index = json.loads(args.index.read_text())
    missing = []
    for case in index["cases"]:
        rel = Path(case["path"]).relative_to(args.bench_root)
        full = args.fullres_root / rel
        if not full.exists():
            missing.append(str(full))
            continue
        case["path_fullres"] = str(full)
    if missing:
        raise SystemExit(f"{len(missing)} full-res files missing, e.g. {missing[0]}")

    tmp = args.index.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(index))
    os.replace(tmp, args.index)
    print(f"path_fullres attached to {len(index['cases'])} cases in {args.index}")


if __name__ == "__main__":
    main()
