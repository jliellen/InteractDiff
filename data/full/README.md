# PR Cell Trajectories

This directory contains agent trajectories represented as ordered PR-quadtree
leaf-cell sequences.

Files:
- `trajectories.csv.gz` has one row per trajectory segment.
- `trajectory_cell_runs.csv.gz` has one row per consecutive run in the same quadtree cell.
- `cell_vocabulary.csv` maps integer cell tokens back to quadtree leaf ids.
- `summary.json` records input/output counts and generation parameters.

The normalized run table is usually the most efficient representation for large
datasets. Expanding a sequence means repeating each `cell_token` in
`cell_runs` by its `observations`, ordered by `trajectory_id, run_index`.
