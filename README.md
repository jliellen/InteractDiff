# InteractDiff and InteractDiff++

Given recent movement histories, can we predict who will meet, where and when,
and in what order? A meeting depends on agents being near each other at the
same time. The example shows how three routes lead to meetings at a café,
an office, and a park.

[![Three agents' routes and the timing of their meetings at a café, an office, and a park](images/motivation.png)](images/motivation.pdf)

## From trajectories to interactions

**InteractDiff** predicts how long each agent will stay in its current cell
and uses masked diffusion to forecast future quadtree cell visits and their
durations. It reconstructs a trajectory for each agent and detects when agents
occupy the same or nearby cells at the same time.

**InteractDiff++** uses the same trained model to generate several reachable
trajectories per agent. It samples joint futures to estimate the chance of
each interaction and the chance it starts before another when both occur.

<details>
<summary>Model diagrams</summary>

[![InteractDiff architecture](images/InteractDiff_architecture.png)](images/InteractDiff_architecture.pdf)

[![InteractDiff++ architecture](images/InteractDiff%2B%2B_architecture.png)](images/InteractDiff%2B%2B_architecture.pdf)

[Prediction pipeline](images/Prediction_pipeline.pdf)

</details>

## Results

InteractDiff improved strong and weak interaction F1 over the strongest
baseline on all five datasets, including real taxi trajectories from Rome and
Porto. The figure also shows trajectory and interaction-order results and the
ATL Metro comparison with temporal link prediction methods.

![InteractDiff results on five datasets and strong interaction precision, recall, and F1 on ATL Metro](images/Results.png)

## Install and try the example

Run the commands from the repository root. The examples use Python 3.10.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
bash run/toy_experiment.sh
```

The toy example trains a small InteractDiff run on CPU and writes its
checkpoint and evaluation metrics under `outputs/toy_experiment`.

## Train and evaluate InteractDiff

The default scripts use the processed ATL Metro trajectories in
[`data/full`](data/full/README.md). The files contain all 3,000 agents, and the
scripts assign cohorts at runtime. For a custom dataset, set `DATA_DIR` to a
directory with `trajectory_cell_runs.csv.gz`, `cell_vocabulary.csv`, and
`summary.json`.

```bash
bash run/train.sh
TEST_AGENT_PARTITION=non_heldout OUTPUT_JSON=outputs/interactdiff/test_non_heldout.json bash run/evaluate.sh
TEST_AGENT_PARTITION=heldout OUTPUT_JSON=outputs/interactdiff/test_heldout.json bash run/evaluate.sh
bash run/sample.sh
```

The default split assigns 20% of agents to the `heldout` cohort and excludes
them from training and validation. The `non_heldout` cohort supplies the first
20 days for training and the next 5 days for validation. The scripts above
score each cohort separately on the final 5 days. The five-minute synthetic
setup uses 32 history events, a 36-step forecast horizon, and 12 future event
slots. Set `SEED`, `TRAIN_DAYS`, `VAL_DAYS`, and `HELDOUT_AGENT_RATIO` for
another run.

Trajectory accuracy measures exact dense sequence matches. Remaining-dwell
MAE is in forecast steps. In the one-step contact protocol, strong interactions
require the same leaf and weak interactions require distinct leaves with the
same immediate parent. The evaluator scores pair, type, time step, and cells
within each forecast window.

## Evaluate InteractDiff++

Create a reachability cache using the point assignments from the same
quadtree as the model vocabulary. InteractDiff++ requires those assignments
in addition to the bundled processed cell sequences. The preprocessing
workflow below produces them from simulator logs.

```bash
DATA_DIR=data/full
python -m interactdiff.preprocessing.build_reachability \
  --data-dir "$DATA_DIR" \
  --assignments /path/to/pr_quadtree_assignments.csv.gz \
  --coordinate-system projected-meters \
  --output outputs/reachability.npz

python -m interactdiff.evaluate_interactdiff_pp \
  --data-dir "$DATA_DIR" \
  --checkpoint outputs/interactdiff/best.pt \
  --reachability-cache outputs/reachability.npz \
  --test-agent-partition non_heldout \
  --output-json outputs/interactdiff_pp/test_non_heldout.json
```

Match the cache builder's day split, holdout ratio, and split seed to the
checkpoint. Use `--coordinate-system lonlat` when the assignments contain
longitude and latitude. The cache defaults to the 0.95 quantile of movement
distances in the training split. Use `--test-agent-partition heldout` to score
the heldout cohort separately. The evaluator uses up to 10 candidate
paths per agent and 100 scenarios per window. It reports trajectory accuracy,
strong and weak interaction coverage, and occurrence and order Brier scores.
Occurrence scores use individual time steps. Order scores merge consecutive
steps into episodes and match them one-to-one within each window by agent pair,
interaction type, corresponding cells, and positive temporal overlap. Order
Brier is computed on jointly matched pairs and reported alongside order coverage.

## Prepare simulator data

Generate mobility logs with
[generate-mobility-dataset](https://github.com/onspatial/generate-mobility-dataset).
The preprocessing scripts read `logs/AgentStateTable.tsv` or
`AgentStateTable-*.tsv.zip` chunks.

```bash
RUN_DIR=/path/to/simulator_run bash run/preprocess.sh
DATA_DIR=data/cell_trajectories bash run/train.sh
```

The first command creates point assignments under
`$RUN_DIR/derived_pr_quadtree` and writes the model inputs to
`data/cell_trajectories`. Use that data directory for evaluation and
reachability preprocessing.

