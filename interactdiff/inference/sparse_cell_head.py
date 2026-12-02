"""Project the current-slot hidden state onto reachable cells and EOS."""
from __future__ import annotations

import numpy as np
import torch
from torch.nn import functional as F


def allowed_cell_ids(model, cache, previous):
    destinations = cache[previous]
    destinations = destinations[(destinations != previous) & (destinations != model.mask_cell_id)
                                & (destinations != model.pad_cell_id)]
    return np.sort(np.append(destinations, model.pad_cell_id))


def denoise_hidden(denoiser, cells, durations, diffusion_step, history_hidden,
                   history_pooled, current_state_embedding, history_padding_mask=None):
    """Same operations as EventDenoiser.forward, stopping before either head.

    Kept outside the trained model deliberately. Regression tests compare every
    hidden element with the unchanged forward, including its causal mask.
    """
    if denoiser.training:
        raise ValueError("Sparse cell output is inference-only; call model.eval()")
    positions = torch.arange(cells.shape[1], device=cells.device).unsqueeze(0)
    diffusion_step = diffusion_step.clamp_min(0).clamp_max(denoiser.diffusion_embedding.num_embeddings - 1)
    condition = (denoiser.diffusion_embedding(diffusion_step).unsqueeze(1)
                 + denoiser.history_proj(history_pooled).unsqueeze(1)
                 + denoiser.current_proj(current_state_embedding).unsqueeze(1))
    tgt = (denoiser.cell_embedding(cells) + denoiser.duration_embedding(durations)
           + denoiser.position_embedding(positions) + condition)
    hidden = denoiser.decoder(tgt=tgt, memory=history_hidden,
        tgt_mask=denoiser.causal_future_mask(cells.shape[1], cells.device),
        memory_key_padding_mask=history_padding_mask)
    return denoiser.norm(hidden)


def cell_topk(probabilities, ids, width):
    """Positive candidates only; exact ties use ascending cell ID in both paths."""
    k = min(width, probabilities.shape[-1])
    values, positions = probabilities.topk(min(k + 1, probabilities.shape[-1]), dim=-1)
    # torch.topk's tie order depends on vocabulary length. Resolve positive ties
    # explicitly so dense masking and ragged projection cannot disagree on them.
    ties = ((values[:, 1:] == values[:, :-1]) & (values[:, 1:] > 0)).any(-1)
    positions = positions[:, :k].clone()
    if ties.any():
        positions[ties] = probabilities[ties].argsort(descending=True, stable=True)[:, :k]
    values = probabilities.gather(1, positions)
    return values, ids.expand(probabilities.shape[0], -1).gather(1, positions)


def grouped_reachable_logits(model, hidden, allowed):
    """Share weights across rows with the same ordered candidate set."""
    groups = {}
    for row, destinations in enumerate(allowed):
        destinations = np.asarray(destinations, dtype=np.int64)
        key = destinations.tobytes()
        if key not in groups:
            groups[key] = (destinations, [])
        groups[key][1].append(row)
    head = model.denoiser.cell_head
    for destinations, rows in groups.values():
        ids = torch.as_tensor(destinations, device=hidden.device)
        owners = torch.tensor(rows, device=hidden.device)
        logits = F.linear(hidden[owners], head.weight.index_select(0, ids),
                          None if head.bias is None else head.bias.index_select(0, ids))
        yield owners, ids, logits


def sparse_target_probabilities(model, hidden, allowed, targets):
    result = hidden.new_zeros(len(hidden))
    for owners, ids, logits in grouped_reachable_logits(model, hidden, allowed):
        selected = torch.searchsorted(ids, targets[owners])
        if (selected >= len(ids)).any() or not torch.equal(ids[selected], targets[owners]):
            raise ValueError("Forced token is outside the reachable set")
        result[owners] = logits.softmax(-1).gather(1, selected[:, None]).squeeze(1)
    return result


def sparse_candidates(model, hidden, allowed, width):
    shape = (len(hidden), min(width, model.num_cells))
    probabilities = hidden.new_zeros(shape)
    cells = torch.zeros(shape, dtype=torch.long, device=hidden.device)
    for owners, ids, logits in grouped_reachable_logits(model, hidden, allowed):
        p, selected = cell_topk(logits.softmax(-1), ids[None], width)
        k = p.shape[-1]
        probabilities[owners, :k], cells[owners, :k] = p, selected
    return probabilities, cells
