# Artifacts

## Trained models

`make models` downloads `vista-models-2.0.tar` from the release `v2.0` of this repository and unpacks it into
`models/`: the 122 models behind the reported numbers, 460 MB, with `MANIFEST.csv` (name, training run and file it
was copied from, size, sha256) and `SHA256SUMS`.

| Folder | Models |
|---|---|
| `phase1/` | `{vista,lstm}_seed{0,1,2}.pt`, the checkpoint chosen on the tuning episodes. Training-route test: `imitation_*` (imitation alone), `scratch_*` (PPO from random weights) and `scratch_long_*` (the same with three times the steps) |
| `phase2/` | `{vista,lstm}_seed{0,1,2}.pt`, the checkpoint chosen on the tuning episodes. Shortlist test: `vista_{k15,k90,kdrawn}_seed{0,1,2}.pt`. `vista_large_seed0.pt` (3.1 M parameters) and its imitation start `imitation_vista_large_seed0.pt` |
| `phase3/` | `{vista,lstm}_{240,480,960,1920}_seed{0,1,2}.pt`, `vista_large_1920_seed{0,1,2}.pt` (3.1 M parameters), and imitation alone `imitation_{vista,lstm,vista_large}_1920_seed0.pt` |
| `ablations/` | `{categorical,pool,nolstm,noteam,retr_random}_seed{0,1,2}.pt` (1,920 objects) |
| `alerts/` | `{vista,nolstm}_gamma{065,075,085}_seed{0,1,2}.pt` |
| `bistatic/` | `{vista,noteam}_seed{0,1,2}.pt` (240 objects) |
| `delayed_catalogue/` | `{vista,lstm,nolstm,noteam}_seed{0,1,2}.pt`, trained with the catalogue shared every 15 min |

Load one with `vista eval CONFIG --checkpoint FILE`. The config and settings of each are in
[REPRODUCE.md](REPRODUCE.md).

## Results

`results/evals/`: 318 evaluation runs, the data behind every number, table and figure of the paper.
`results/timing.csv`, `results/topk_p2_timing.csv`: the timing measurements.
`results/oneshot_p1.csv`, `results/rso_p1.csv.gz`, `results/topk_p2.csv`, `results/ktrain_p2.csv`: the Phase I
one-factor tests and per-object uncertainty, and the Phase II shortlist tests.
`results/allocation_p3.csv`, `results/cooperation_p3.csv`: what each sensor does in Phase III, summarised from
step-by-step records of 12 episodes per method (`tools/record_p3.py`).
`results/record_p1/`, `results/diagnostics_p1/`: VISTA's internal states in Phase I and their analysis
(`tools/geometry_probe.py`, `tools/diagnostics.py`).
`results/tables/`, `results/figures/`: the tables and figures, written by `make tables figures`.
