# InteractDiff

This repo contains the source code for InteractDiff, a trajectory-based event-level diffusion framework for Spatio-Temporal Interaction Order Prediction (ST-IOP). The method represents mobility as stay events with locations and dwell durations. Given historical stay-event sequences, the current location, elapsed dwell time, and temporal context, InteractDiff predicts remaining dwell time and generates future departure events using discrete masked diffusion with causal self-attention. The generated events are expanded into dense future trajectories, from which interactions are constructed through explicit spatio-temporal co-occurrence and ordered by predicted start time.

![InteractDiff architecture](images/architecture.png)

The model works on compressed stay events instead of dense 5-minute location
sequences. For each anchor time, it predicts:

- how long the agent remains in the current quadtree cell;
- the next departure events as `(cell, dwell)` pairs;
- the expanded dense future used for trajectory and interaction metrics.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

## Data

The repository includes the processed data used by the main experiment under
`data/full`. The original simulator data was generated with
[onspatial/generate-mobility-dataset](https://github.com/onspatial/generate-mobility-dataset).

A processed trajectory directory contains:

- `trajectory_cell_runs.csv.gz`
- `cell_vocabulary.csv`
- `summary.json` from the PR-quadtree preprocessing step

By default the run scripts read `data/full`.

For a quick end-to-end run, use the built-in toy experiment:

```bash
bash run/toy_experiment.sh
```

To rebuild the processed files from a simulator run, first generate the raw
mobility logs with the simulator repo above. The preprocessing code here expects
the simulator output directory to contain `logs/AgentStateTable.tsv`, or archived
`AgentStateTable-*.tsv.zip` chunks produced by that simulator.

```bash
RUN_DIR=/path/to/simulator_run bash run/preprocess.sh
```

This writes the quadtree under `$RUN_DIR/derived_pr_quadtree` and the model
input files under `data/cell_trajectories`.

## Train

```bash
bash run/train.sh
```

Useful overrides:

```bash
DATA_DIR=/path/to/processed_data OUTPUT_DIR=outputs/main DEVICE=cuda bash run/train.sh
```

## Evaluate

```bash
OUTPUT_DIR=outputs/main bash run/evaluate.sh
```

Metrics are printed and also written to `$OUTPUT_DIR/test_metrics.json`.

## Sample

```bash
OUTPUT_DIR=outputs/main bash run/sample.sh
```

This prints a few predicted futures from the trained checkpoint.
