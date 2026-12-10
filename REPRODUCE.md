# Reproducing the paper

Every reported number is a paired comparison of evaluation runs stored in `results/evals/<RUN>.trajectory.csv.gz`
(catalogue mean uncertainty every 30 steps) and `<RUN>.episodes.csv`. This page says how each run was made.
`python tools/compare.py REF RUN ...` prints the comparison, `make tables figures` rebuilds the paper's tables and
figures from these files alone, into `results/tables` and `results/figures`.

## Setup and check

Linux or WSL2, Python 3.12, gcc, and an NVIDIA GPU for training (evaluation runs on CPU).

```bash
make setup        # TORCH=cpu for a machine without a GPU
make smoke        # under 2 minutes: every preset and ablation builds, the policy runs, the scheduler runs
make models       # the paper's trained models into models/ (checksums verified)
```

## Evaluation protocol

`scripts/evaluate.sh OUT CONFIG EPISODES FIRST_SEED STEPS PARTS [vista eval arguments]` runs the episodes in
parallel processes, one core each, and writes `OUT.trajectory.csv.gz` and `OUT.episodes.csv`. Policies sample their
actions (seeded by the episode seed). The number of parallel parts does not change the result.

| Phase | Held-out episodes | Tuning episodes (model choice) | Steps of 5 s |
|---|---|---|---|
| I | 100 from seed 30000 | 48 from seed 62000 | 4000 (5.56 h) |
| II | 48 from seed 52000 | 16 from seed 62000 | 8640 (12 h) |
| III | 48 from seed 42 | 48 from seed 62000 | 3600 (5 h) |

## Training route

```bash
scripts/experiment.sh CONFIG SEED OUT [--set section.key=value ...]
```

imitation of the config's classical teacher (6 DAgger iterations) → PPO from the last imitation model, training seed
42 + SEED → model choice → held-out evaluation. Phases I and II keep the checkpoint that is best on the tuning
episodes; Phase III keeps the last model. Phase II PPO starts from mid-episode states of the rollout planner:

```bash
scripts/snapshots.sh runs/snapshots          # 16 planner episodes, a state every 15 min
SNAPSHOTS=runs/snapshots scripts/experiment.sh configs/phase2_vista.ini 0 runs/p2_vista_s0
```

A Phase III model at 1,920 objects takes about 1.5 h on one L40S GPU and 14 cores. The hyperparameters in the presets
come from Protein sweeps (`scripts/sweep.py`, search space in each config's `[sweep]` section, every trial started
from the imitation model and scored on the tuning episodes).

## Runs behind each result

Seeds: a run name without a suffix is training seed 0, `-s1` and `-s2` are seeds 1 and 2. Models are in
`models/` under the names of [ARTIFACTS.md](ARTIFACTS.md).

**Phase I** (`configs/phase1_*.ini`): `P1SEED-vista-s{0,1,2}`, `P1SEED-lstm-s{0,1,2}` (the models of
`scripts/experiment.sh`), `SCHED-p1` (`--classical sched`), `REF-p1-rollout` (`--classical rollout`).
Result: VISTA −3.8 ± 1.1 % against the planner (`tools/compare.py REF-p1-rollout P1SEED-vista-s0 ...`).
- Training route (table `training_route`): `P1DAG-{vista,lstm}-s{0,1,2}`, the imitation models alone
  (`phase1/imitation_*`), `P1SCR1X-*`, PPO from random weights with the same settings and the route's PPO epochs,
  VISTA 327 and flat LSTM 1474 (`phase1/scratch_*`), and `P1SCR-*`, the same run continued to three times those
  epochs, checkpoint chosen on the tuning episodes (`phase1/scratch_long_*`).
- One-factor zero-shot tests (figure `fig_phase1` (c), `results/oneshot_p1.csv`): the Phase I models, the scheduler
  and the planner on the first 24 held-out episodes with one setting changed, catalogue size 45 to 120
  (`--set env.num_rso=N --set env.shortlist=1`), inclination band shifted by −30° to +90°
  (`env.rso_inc_min`, `env.rso_inc_max`), eccentricity up to 0.055 (`env.rso_e_max`), initial uncertainty scaled
  by 0.5 to 4 (`env.u_init_*`, `env.sigma_vel_init*`) and measurement noise 25 to 200 m (`env.ekf_meas_sigma`).
- Per-object uncertainty (figure `fig_phase1` (b), `results/rso_p1.csv.gz`): the 100 held-out episodes with
  `--rso-every 720`. VISTA's internal states (`results/record_p1`, `tools/geometry_probe.py`): 8 episodes per
  scenario with `--record-every 20`.

**Phase II** (`configs/phase2_*.ini`): `P2FINAL-vista` and `P2FINAL-lstm` (seed 0), `P2SEED-{vista,lstm}-s{1,2}`,
`REF-p2v5-sched`, `REF-p2v6-rollout`. Result: VISTA −10.5 ± 0.2 % against the planner.
- Without retraining at 40,000 and 60,000 objects: `S{40,60}k-{vista,lstm,sched,rollout}`, the seed-0 models with
  `--set env.num_rso=N` (figure `fig_phase2` (b)). The same runs at 2,000 objects (`S2k-*`) are kept in
  `results/evals` and are not in the paper.
- Sizing study: `G{20,30,40,60}k-s{S}-{vista,sched,rollout}`, 8 held-out episodes each, S sensors with
  `--set env.num_agents=S --set policy.num_agents=S --set env.orbit_{0,1,2}_num_sats=S/3` (figure `fig_phase2` (c)
  and (d)). The cells with S = 6, 9, 12, 18, 24, 36 and 48 run 12 h. The cells that search the smallest network in
  steps of three sensors (S = 15, 21, 27, 30, 33 and from 39 on) run 5 h (`--steps 3600`), which is all the criterion
  needs: the first 5 h of a 12-h run are identical. The fit of the recovery time uses VISTA's cells that reach 1 km
  within 5 h in at least 80 % of the episodes. The cells with 2,000 objects (`G2k-*`) are kept and are not in the
  paper.
- Shortlist size: the VISTA models evaluated with K = 15 to 90 candidates (`--set env.rso_top_k=K
  --set policy.rso_top_k=K`, `results/topk_p2.csv`, decision times in `results/topk_p2_timing.csv`), and VISTA trained
  with K = 15, K = 90 or K drawn per episode between 15 and 90 (`--set env.rso_top_k=90 --set policy.rso_top_k=90
  --set env.rso_top_k_min=15`), the route of the K = 60 model with only K changed, evaluated the same way
  (`results/ktrain_p2.csv`, figure `fig_phase2` (e), models `phase2/vista_{k15,k90,kdrawn}_*`).
- VISTA with 3.1 M parameters, one training seed: `P2FINAL-3m-vista` (`phase2/vista_large_seed0.pt`), `phase2_vista`
  with the size settings of the Phase III model below, `--set train.learning_rate=0.0003644600465427845` and
  `--set train.clip_coef=0.08102181465364994`. Imitation alone: `IMITEVAL-p2-3m-vista`
  (`phase2/imitation_vista_large_seed0.pt`).

**Phase III** (`configs/phase3_*.ini`, `--set env.num_rso=N` for N = 240, 480, 960, 1920):
`R{N}[-s1|-s2]-{vista,lstm}`, `SCHEDR-{N}`, `ROLLR3-{N}`; tuning-episode twins start with `T` (table
`main_results`, figure `fig_phase3` (a)). The paper shows the tests below in figure `fig_phase3`; their numbers
are the tables of `results/tables`, written by `make tables`.
- Look-ahead of the planner: 12 steps and 2 branches, the best of 6, 12 and 24 steps with 2 and 4 branches on the
  tuning episodes with 240 and 1,920 objects (`TROLL-{N}-h{H}-b{B}`, against `TSCHEDR-{N}`,
  `--set classical.rollout_horizon=H --set classical.rollout_branch=B`). `ROLLR2-{N}` is the planner with 6 steps.
- What each sensor does (figure `fig_phase3` (b), `results/allocation_p3.csv`, `results/cooperation_p3.csv`): the
  first 12 held-out episodes of every method at 240 and 1,920 objects, recorded step by step with
  `python tools/record_p3.py record OUT/<method>-<N>[-sK].npz CONFIG N 42 12 (--checkpoint MODEL | --classical
  sched|rollout)` and summarised with `python tools/record_p3.py summary OUT`. The recorded episodes are those of
  the evaluation runs (same final uncertainty, attempts and misses).
- Ablations at 1,920 objects, `configs/ablations/<variant>.ini`: `A1920[-sK]-{categorical,pool,nolstm,noteam,
  retr_random}` (table `ablations`).
- Teammate information degraded at evaluation, seed-0 model: `TM1920-{delay1,delay6,delay12,delay60}`
  (`--teammate-delay`), `TM1920-{drop25,drop50,drop100}` (`--teammate-drop`), `TM1920-zero` (`--teammate-zero`)
  (table `teammates`).
- Catalogue shared every Y steps (`--set env.catalogue_sync_steps=Y`, Y = 12, 60, 180, 720): `CAT{Y}-1920[-sK]-
  {vista,lstm}`, the scheduler ignoring the teammates' broadcasts `CAT{Y}-1920-sched`
  (`--set classical.team_memory=False`) and using them `CATTM{Y}-1920-sched` (table `catalogue_delay`).
- Trained with the catalogue shared every 180 steps, evaluated at interval E: `D180at{E}-1920[-sK]-{vista,lstm,
  nolstm}` (table `catalogue_delay_trained`), and VISTA without teammate tokens trained and evaluated the same way,
  `D180at180-1920[-sK]-noteam` (`configs/ablations/noteam.ini`, figure `fig_phase3` (f)).
- Regional alerts, `configs/ablations/{alert,nolstm_alert}.ini`, γ = 0.65, 0.75, 0.85 (`--set train.gamma=`):
  `AL1920[-sK]-{vista,nolstm}`, `ALG75-*`, `ALG85-*`, the scheduler ignoring the alerts `SCHEDA0-1920`
  (`--set classical.alert_aware=False`) and keeping them `SCHEDAA-1920` (table `alerts`).
- Bistatic radar pair at 240 objects, `configs/ablations/{bistatic,noteam_bistatic}.ini`: `BF240[-sK]-{vista,noteam}`,
  the scheduler with and without following the transmitter `SCHEDBF{1,0}-240`.
- VISTA with 3.1 M parameters: `R1920[-sK]-3m-vista`, `phase3_vista` with `--set policy.d_model=192
  --set policy.hidden_size=192 --set policy.transformer_num_layers=6 --set rnn.input_size=192
  --set rnn.hidden_size=192` and the PPO settings of its own sweep, `--set train.learning_rate=0.0003644600465427845
  --set train.gamma=0.6775111976587501 --set train.ent_coef=0.001502248796723405
  --set train.clip_coef=0.08102181465364994`.
- Imitation alone: `IMITEVAL-r1920-{vista,lstm,3m-vista}` (`phase3/imitation_*`).

**Timing** (`results/timing.csv`, table `timing`): median time per decision of the whole team on one core of an
Intel Xeon 6767P, 300 timed steps per method (200 in Phase II).

## Code version and other machines

The results were produced during the revision with earlier states of this code, on Intel Xeon 6767P cores. On that
machine the released code and models give the stored trajectories exactly.

On another CPU the arithmetic can differ in the last digit. Most runs are unaffected: every Phase I and Phase III
run recomputed on a laptop agrees with the stored one to rounding, and so do the first hundreds of steps of the
Phase II runs. Over a 12-h Phase II episode such a difference can change one sampled decision, and the episode then
follows another path of the same quality. Of three such episodes recomputed on a laptop one was identical and two
ended 0.1 % and 0.6 % away from the stored ones. Compare those runs over the evaluation episodes, not step by step.
