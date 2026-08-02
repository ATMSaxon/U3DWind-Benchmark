"""Launch the still_ray shard army on the hkust box.

Reproduces the IE test-case membership (inflow_speed >= q90 threshold over the
manifest, matching data.task5_dataset.split_indices which puts whole cases in
the test set), splits the cases round-robin over N shards, and spawns one
below-normal-priority python per shard with a 2-thread BLAS cap. The launcher
exits immediately; the shard processes keep running on their own.
"""
from __future__ import annotations

import json
import os
import subprocess

import numpy as np

MAN = r"D:\zhoushixiong\laat_benchmarks\cache\task5_v2\task5_manifest.json"
CODE = r"D:\zhoushixiong\laat_benchmarks\code"
PY = r"C:\Users\zhoushixiong\miniconda3\envs\laat\python.exe"
LOGDIR = r"D:\zhoushixiong\laat_benchmarks\logs\revision"
OUT = (r"D:\zhoushixiong\laat_benchmarks\code\runs_v2\task5\still_ray"
       r"\IE\seed0\shards")
N = 16

with open(MAN) as f:
    d = json.load(f)
speeds = [float(c["inflow_speed"]) for c in d["cases"]]
thr = float(np.quantile(np.asarray(speeds), 0.9))
test = [c["case_id"] for c in d["cases"]
        if float(c["inflow_speed"]) >= thr]
print(f"threshold {thr}; test cases {len(test)}")
assert len(test) == 47, f"expected 47 IE test cases, got {len(test)}"

env = dict(os.environ,
           LAAT_CACHE_ROOT=r"D:\zhoushixiong\laat_benchmarks\cache",
           OMP_NUM_THREADS="2", MKL_NUM_THREADS="2",
           OPENBLAS_NUM_THREADS="2", CUDA_VISIBLE_DEVICES="")
flags = (subprocess.BELOW_NORMAL_PRIORITY_CLASS
         | subprocess.CREATE_NEW_PROCESS_GROUP)
n_live = 0
for k in range(N):
    cs = test[k::N]
    if not cs:
        continue
    lf = open(os.path.join(LOGDIR, f"t5shard_{k}.log"), "a")
    subprocess.Popen(
        [PY, "-u", r"scripts\t5_shard_still.py",
         "--config", r"configs\task5\still_ray.yaml",
         "--cases", ",".join(cs), "--out", OUT],
        cwd=CODE, env=env, stdout=lf, stderr=subprocess.STDOUT,
        creationflags=flags)
    n_live += 1
print(f"launched {n_live} shards")
