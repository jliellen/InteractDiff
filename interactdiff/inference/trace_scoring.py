"""Replay a feasible greedy forecast under the constrained decoder probabilities."""
from __future__ import annotations

import math

import numpy as np
import torch

from interactdiff.inference.interactdiff_pp_decoder import PathHypothesis
from interactdiff.inference.sparse_cell_head import allowed_cell_ids, denoise_hidden, sparse_target_probabilities
from interactdiff.utils.duration_bins import bin_to_duration
from interactdiff.utils.event_expand import expand_departure_events_to_dense


def baseline_sequences(model, baseline):
    """Exact original raw prefixes that contribute to its dense horizon."""
    sequences=[]
    for row, remaining in enumerate(baseline["predicted_remaining_current_dwell_steps"]):
        sequence, covered = [], int(remaining)
        for c,d in zip(baseline["event_cell_tokens"][row].tolist(),baseline["event_duration_tokens"][row].tolist()):
            if covered >= model.horizon_steps: break
            if c == model.mask_cell_id: continue
            sequence.append((c,d))
            if c == model.pad_cell_id: break
            covered += bin_to_duration(d)
        sequences.append(sequence)
    return sequences


def path_is_reachable(path, current, cache):
    """Departure events may neither self-loop nor leave the reachable mask."""
    for cell,dwell in path.events:
        ids=cache[current]; index=np.searchsorted(ids,cell)
        if cell==current or dwell<=0 or index>=len(ids) or ids[index]!=cell: return False
        current=cell
    return True


@torch.no_grad()
def replay_reachable_greedy(model, cache, batch, baseline, encoded):
    """Return feasible original raw traces only; rejected rows are None.

    Never repair/merge an infeasible raw prefix or assign it a 1e-12 pseudo-score.
    InteractDiff's dense output stays a separate unchanged baseline. The sparse
    replay projects only reachable cells, even for a feasible token outside top-k.
    """
    device = batch["current_cell"].device
    current=batch["current_cell"].tolist(); sequences=baseline_sequences(model,baseline)
    paths=[]
    for row,seq in enumerate(sequences):
        previous=current[row]; feasible=True
        for cell,duration in seq:
            ids = allowed_cell_ids(model, cache, previous)
            index=np.searchsorted(ids,cell)
            if index>=len(ids) or ids[index]!=cell:
                feasible=False; break
            if cell==model.pad_cell_id: break
            if not 1<=duration<model.num_duration_bins:
                feasible=False; break
            previous=cell
        paths.append(PathHypothesis(int(baseline["predicted_remaining_current_dwell_steps"][row]),
            is_original_greedy=True) if feasible else None)
    if not any(path is not None for path in paths):
        return paths
    probabilities = model.remaining_head(torch.cat([
        encoded["history_pooled"], encoded["current_state_embedding"]
    ], dim=-1)).softmax(-1)
    classes = baseline["predicted_remaining_current_dwell_classes"].to(device)
    selected = probabilities.gather(1, classes[:, None]).squeeze(1).tolist()
    for path, cls, prob in zip(paths, classes.tolist(), selected):
        if path is not None:
            path.remaining_dwell_class = cls
            path.remaining_dwell_probability = prob
            path.log_trace_score = math.log(max(prob, 1e-12))
    slots = model.future_event_slots
    for slot in range(slots):
        rows=[row for row,path in enumerate(paths) if path is not None and slot<len(sequences[row])]
        if not rows: break
        owners=torch.tensor(rows,device=device)
        cells,durations=model._initial_noisy_future(len(rows),device)
        allowed=[]; targets=[]; dwell_targets=[]
        for local,row in enumerate(rows):
            seq=sequences[row]
            if slot:
                cells[local,:slot]=torch.tensor([c for c,_ in seq[:slot]],device=device)
                durations[local,:slot]=torch.tensor([d for _,d in seq[:slot]],device=device)
            previous=seq[slot-1][0] if slot else current[row]
            allowed.append(allowed_cell_ids(model, cache, previous))
            cell,duration=seq[slot]; targets.append(cell)
            dwell_targets.append(0 if cell==model.pad_cell_id else duration)
        inputs=(cells,durations,torch.full((len(rows),),math.ceil(model.diffusion_steps*(slots-slot)/slots),dtype=torch.long,device=device),
            encoded["history_hidden"][owners],encoded["history_pooled"][owners],encoded["current_state_embedding"][owners])
        kwargs=dict(history_padding_mask=encoded["history_padding_mask"][owners])
        target=torch.tensor(targets,device=device)
        hidden = denoise_hidden(model.denoiser, *inputs, **kwargs)[:, slot]
        dwell_logits = model.denoiser.duration_head(hidden)
        cp = sparse_target_probabilities(model, hidden, allowed, target)
        dp=dwell_logits.softmax(-1).gather(1,torch.tensor(dwell_targets,device=device)[:,None]).squeeze(1)
        for row,cell,duration,prob,dwell_prob in zip(rows,targets,dwell_targets,cp.tolist(),dp.tolist()):
            path=paths[row]; path.cell_probs.append(prob); path.log_trace_score+=math.log(max(prob,1e-12))
            if cell!=model.pad_cell_id:
                path.events.append((cell,bin_to_duration(duration))); path.duration_bins.append(duration)
                path.dwell_probs.append(dwell_prob); path.log_trace_score+=math.log(max(dwell_prob,1e-12))
    for row,path in enumerate(paths):
        if path is None: continue
        path.mean_log_trace_score=path.log_trace_score/max(1,len(path.cell_probs)+len(path.dwell_probs)+1)
        path.dense_trajectory=np.asarray(expand_departure_events_to_dense(current[row],path.remaining_dwell,path.events,model.horizon_steps),dtype=np.int32)
        path.finished=True
        if not path_is_reachable(path,current[row],cache): raise AssertionError("Invalid greedy trace")
        if not np.array_equal(path.dense_trajectory,baseline["predicted_dense_cells"][row].numpy()):
            raise AssertionError("Feasible greedy replay changed original prediction")
    return paths
