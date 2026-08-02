# U3DWind Benchmark

Benchmark code and protocols for **U3DWind: A Low Altitude Wind Field Dataset
and Benchmark for Urban Air Mobility**.

U3DWind is a building-resolved urban wind-field dataset generated with the
GPU-accelerated LBM-LES framework
[LatticeUrbanWind](https://github.com/hweifluids/LatticeUrbanWind), covering five
megacities (Beijing, Shanghai, Guangzhou, Shenzhen, Hong Kong), 16 inflow
directions, three reference wind speeds, and three seasonal scenarios
(720 stationary cases). Released fields: time-averaged 3D3C velocity, TKE,
density, and fluid-solid masks.

## Benchmark tasks

| Task | Kind | Split | Test size |
|------|------|-------|-----------|
| 1. Wind-field surrogate prediction | core | IE (held-out inflow directions 90/270 deg) | 18 cases |
| 3. Sparse-sensor reconstruction | core | IE | 36 cases, 16/64/256 sensors |
| 2. Airworthiness wind-compliance risk | downstream | IE | 18,000 trajectories |
| 4. Site wind-exposure ranking | downstream | SO (slot hold-out, seed 0) + CC | 64 queries / 144 queries |
| 5. UAV noise propagation | downstream | IE | 47 cases x 16 sources = 752 items |

A cross-city (CC) hold-out (train on Shanghai, test on Hong Kong) is provided
for Tasks 1 and 4.

## Layout

- `models/` — all baselines, one file per model (`task1_surrogate/`,
  `task2_risk/`, `task3_sensors/`, `task4_vertiport/`, `task5_noise/`)
- `configs/` — one YAML per (task, model): every hyperparameter used in the paper
- `scripts/run_benchmark.py` — the single entry point; stamps `metric_version`
  and full provenance into every `metrics.json`
- `scripts/build_tables.py` — regenerates the paper tables from a results tree
- `data/` — dataset loaders, split definitions (`data/splits.py`), label
  generators (Task 5 reference acoustic solver included)
- `metrics/` — metric implementations (field, rank, acoustic)

## Reproducing a table row

```bash
python scripts/run_benchmark.py --task 1 --model unet3d --split IE --seed 0 --out runs_v2
```

Splits are deterministic given (task, split, seed); see `data/splits.py`.
Metric definitions are versioned (`metric_version: 2026-07-29-revision`).

## Data access

The 20 m public release is being deposited in a public repository (link will
appear here). The full-resolution 10 m corpus (>50 TB) is available from the
research group on reasonable request: milo@hkust-gz.edu.cn.

## License

MIT (see `LICENSE`). If you use U3DWind, please cite the paper (citation to be
added on acceptance).
