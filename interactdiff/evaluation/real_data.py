"""Shared, window-local real-GPS metrics for trajectory and direct-link models."""
from __future__ import annotations

from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from interactdiff.utils.cell_geometry import CellGeometry, load_cell_metadata, set_default_geometry
from interactdiff.utils.event_expand import events_to_intervals
from interactdiff.utils.interaction import construct_interactions
from interactdiff.evaluation.interactions import InteractionMetrics, events_from_edges


def windows(dataset):
    grouped=defaultdict(list)
    if hasattr(getattr(dataset,'samples',None),'indices'):
        for i,(anchor,_) in enumerate(dataset.samples.indices):grouped[int(anchor)].append(i)
        return dict(sorted(grouped.items()))
    for i,sample in enumerate(dataset): grouped[int(sample['anchor_timestamp'])].append(i)
    return dict(sorted(grouped.items()))


def load_truth(data_dir):
    frame=pd.read_csv(Path(data_dir)/'interaction_edges.csv.gz')
    result=defaultdict(list)
    for r in frame.itertuples(index=False):
        result[int(r.timestamp)].append((int(r.agent_u),int(r.agent_v),int(r.timestamp),str(r.interaction_type),int(r.cell_u),int(r.cell_v)))
    return result


def truth_for_window(truth, anchor, horizon, agents):
    return events_from_edges([row for t in range(anchor+1,anchor+horizon+1) for row in truth.get(t,[])
                             if row[0] in agents and row[1] in agents])


def evaluate_trajectories(dataset,predicted,data_dir):
    set_default_geometry(CellGeometry(load_cell_metadata(data_dir)))
    truth=load_truth(data_dir);metrics=InteractionMetrics()
    compact=hasattr(getattr(dataset,'samples',None),'indices')
    if compact:
        indices=dataset.samples.indices;anchors,columns=indices[:,0],indices[:,1]
        target=dataset.samples.cells[anchors[:,None]+np.arange(1,dataset.horizon_steps+1),columns[:,None]]
        agents=dataset.samples.agent_ids[columns]
    else:
        target=np.stack([s['target_dense_cells'].numpy() for s in dataset])
        agents=np.array([int(s['agent_id']) for s in dataset])
    predicted=np.asarray(predicted)
    if predicted.shape!=target.shape:raise ValueError('Prediction shape/order must match the frozen evaluation dataset')
    for anchor,indices in windows(dataset).items():
        intervals={int(agents[i]):events_to_intervals(int(agents[i]),anchor+1,predicted[i].tolist()) for i in indices}
        p=construct_interactions(intervals,min_overlap_steps=1)
        g=truth_for_window(truth,anchor,dataset.horizon_steps,set(intervals))
        metrics.observe(anchor,intervals,p,g,dataset.horizon_steps)
    out=metrics.result();out.update(trajectory_exact_sequence_accuracy=float((predicted==target).all(1).mean()),
        trajectory_step_accuracy=float((predicted==target).mean()),num_trajectory_examples=len(target),
        num_eval_agents=len(set(agents)),
        truth_protocol=dataset.real_data_protocol.get('truth_source','raw GPS persistence >=300sec before five-minute query quantization') if hasattr(dataset,'real_data_protocol') else 'external truth labels')
    return out
