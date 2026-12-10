# VISTA

Attention-based multi-agent reinforcement learning for space situational awareness sensor tasking.

![Phase II: twelve space telescopes and 20,000 objects](assets/phase2.gif)

*Phase II. Twelve space telescopes recover a catalogue of 20,000 objects in twelve hours. Each dot is an object
coloured by its uncertainty, and a gold line is a measurement.*

Telescopes and radars that keep a catalogue of resident space objects up to date must decide, every few seconds,
which object each sensor looks at next. A good choice is the object whose next measurement removes the most
uncertainty from the catalogue, but the candidates change at every step, each sensor sees a different set, and the
benefit of a measurement lasts long after it.

Classical methods score each sensor-object pair, for example by expected information gain per unit time, and assign
the sensors jointly. Planners add a look-ahead. Earlier learning approaches used recurrent networks that read every
candidate as a fixed slot of one long input vector, and were mostly compared with simple greedy rules.

VISTA reads each sensor's situation as a set of tokens: the sensor itself, its teammates, and a shortlist of candidate
objects. Encoders shared by all tokens of a type, self-attention, an LSTM and a pointer over the candidates let one
small network serve any number of candidates and sensors. Every policy is first taught to imitate a strong classical
method (DAgger), then improved with PPO, and is compared with that method, a rollout planner, and the recurrent
baseline of earlier work trained the same way.

This repository holds the code of the paper *VISTA: An Attention-Based Multi-Agent Reinforcement Learning
Architecture for Space Situational Awareness Sensor Tasking* (under review): the simulators, the policies, the
classical methods, the training route, every trained model and every evaluation behind a reported number.

<p align="center"><img src="assets/vista_architecture.png" width="520" alt="VISTA architecture"></p>

## Scenarios

| | Phase I | Phase II | Phase III |
|---|---|---|---|
| Sensors | 1 ground sensor | 12 space-based telescopes, 3 orbital planes | 2 telescopes and 2 radars at 4 ground sites |
| Objects | 30 | 20,000 (40,000 and 60,000 without retraining) | 240 to 1,920 |
| Measurements | position | angles only | angles, and range for the radars |
| Pointing | at the true object | at the catalogue estimate, attempts can miss | same, with Earth rotation and lighting |

Every setting is in [configs/](configs), one file per preset, with the Phase III tests in `configs/ablations/`.
The same numbers as a table are in
[results/tables/experiment_reproducibility.tex](results/tables/experiment_reproducibility.tex).

![Phase III: two telescopes and two radars on the ground](assets/phase3.gif)

*Phase III. Two telescopes and two radars on the ground follow 1,920 objects for five hours as the Earth turns. The
telescopes only work at night.*

## Results

Catalogue mean uncertainty averaged over the episode, in km. The last column is VISTA against the better of the two
classical methods, paired over the evaluation episodes. Learned policies are the mean and standard deviation over
three training seeds.

| Scenario | Scheduler | Planner | Flat LSTM | VISTA | VISTA vs best classical |
|---|---|---|---|---|---|
| Phase I, 30 objects | 5.13 | 4.96 | 5.73 ± 0.05 | **4.77** ± 0.05 | −3.8 ± 1.1 % |
| Phase II, 20,000 objects | 16.50 | 15.94 | 16.60 ± 0.02 | **14.26** ± 0.03 | −10.5 ± 0.2 % |
| Phase III, 240 objects | 22.22 | 22.02 | 18.06 ± 0.01 | **17.90** ± 0.08 | −18.7 ± 0.4 % |
| Phase III, 480 objects | 22.42 | 22.78 | 19.46 ± 0.01 | **19.29** ± 0.04 | −14.0 ± 0.2 % |
| Phase III, 960 objects | 24.65 | 24.52 | 22.06 ± 0.03 | **21.60** ± 0.05 | −11.9 ± 0.2 % |
| Phase III, 1,920 objects | 27.80 | 27.05 | 26.47 ± 0.04 | **25.64** ± 0.11 | −5.2 ± 0.4 % |

VISTA has 52,770 to 98,625 parameters, the flat LSTM 2.7 to 3.0 million. A decision for the whole team takes VISTA
0.7 to 2.5 ms on one CPU core.

![Phase II results](results/figures/fig_phase2.png)

*Phase II. Recovery of the catalogue over 12 h, the models trained on 20,000 objects evaluated on up to 60,000, the
smallest network that recovers the catalogue within 5 h, and the size of the shortlist.*

![Phase III results](results/figures/fig_phase3.png)

*Phase III. Catalogue size, how the radars spend their time, ablations, memory, a catalogue shared late and teammate
tokens.*

Any number can be checked with `python tools/compare.py REFERENCE RUN ...` on the stored evaluations in
[results/evals](results/evals). `make tables figures` rewrites every table and figure of the paper from those files.

## Quick start

Linux or WSL2, Python 3.12, gcc.

```bash
git clone https://github.com/RocketNeurons/VISTA-SSA.git && cd VISTA-SSA
make setup TORCH=cpu       # venv, PyTorch, PufferLib 3.0, Raylib, the two simulators
make smoke                 # every preset and ablation, under two minutes on one core
make models                # the trained models of the paper into models/, checksums verified
```

`make setup` without `TORCH=cpu` installs PyTorch for CUDA 12 and compiles PufferLib's training kernel, which is
needed to train.

## Evaluate

```bash
.venv/bin/vista eval phase3_vista --checkpoint models/phase3/vista_1920_seed0.pt \
    --set env.num_rso=1920 --episodes 4 --output runs/demo
.venv/bin/vista eval phase3_vista --classical sched --set env.num_rso=1920 --episodes 4 --output runs/demo_sched
```

Each run writes `episodes.csv` (one row per episode), `trajectory.csv` (uncertainty over time), `final_rso.csv`
(every object at the end) and `manifest.json` (the full configuration and the checksum of the model). The first
command takes half a minute and gives the first four rows of
[results/evals/R1920-vista.episodes.csv](results/evals/R1920-vista.episodes.csv), the second those of
`SCHEDR-1920.episodes.csv`. [REPRODUCE.md](REPRODUCE.md) says what to expect on another CPU.

`--classical sched` is the scheduler and `--classical rollout` the planner. `--set section.key=value` changes any
setting of the preset, `vista list` prints the presets and `vista eval -h` the test options.

`--render` draws the episode in a window. The animations above were recorded with `--frames`, which saves the drawn
frames, and `tools/gif.py`:

```bash
.venv/bin/vista eval phase3_vista --checkpoint models/phase3/vista_1920_seed0.pt --set env.num_rso=1920 \
    --render-every 24 --frames runs/frames --output runs/render
.venv/bin/python tools/gif.py runs/frames phase3.gif
```

On a machine without a display, put `xvfb-run -a -s "-screen 0 1920x1080x24"` before the first command.

## Train

```bash
scripts/experiment.sh configs/phase3_vista.ini 0 runs/p3_1920_s0 --set env.num_rso=1920
```

One call runs the route of every model in the paper for one seed: imitation of the classical teacher, PPO from the
last imitation model, model choice on the tuning episodes and the held-out evaluation. A Phase III model with 1,920
objects takes about 1.5 h on one NVIDIA L40S GPU and 14 cores. The hyperparameters of each preset come from sweeps
(`scripts/sweep.py`, search space in the `[sweep]` section of the preset).

## Reproduce the paper

[REPRODUCE.md](REPRODUCE.md) gives the evaluation protocol, the training route and the command behind every stored
run. [ARTIFACTS.md](ARTIFACTS.md) lists the trained models and the result files.

```bash
make tables       # results/tables, from results/evals and the presets
make figures      # results/figures
```

## Repository

| Path | Contents |
|---|---|
| `vista/` | the package: simulators in C (`envs/phase1`, and `envs/phase2` for Phases II and III), policies, scheduler, rollout planner, imitation, evaluation, command line |
| `configs/` | the six presets and the Phase III ablations, with their sweep spaces |
| `scripts/` | training route, parallel evaluation, Phase II starting states, sweep driver |
| `tools/` | comparisons, the scripts that write the tables and figures, and the GIF tool |
| `results/` | every evaluation behind a reported number (`evals/`), the tables and figures made from them |
| `tests/` | smoke test |

## Versions

- `v2.0`: the revised paper. Every policy is trained by imitation and then PPO and compared with a scheduler and a
  rollout planner. Phase II has 20,000 objects and angles-only measurements, Phase III has Earth rotation and
  lighting.
- `v1.0`: the first submission.

## Citation and licence

The paper is under review and its reference will be added here. Until then please cite the software with
[CITATION.cff](CITATION.cff).

MIT licence. Third-party notices are in [licenses/](licenses).
