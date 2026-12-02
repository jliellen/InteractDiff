"""Compact, lazy fixed-clock real-data windows with bounded physical history."""
from collections.abc import Sequence
import numpy as np

from interactdiff.utils.agent_split import legacy_window_key


def load_observed_grid(data_dir, protocol=None):
    """Read legacy compressed grids or share a large read-only memory map."""
    if protocol is None:
        import json
        protocol = json.loads((data_dir / 'real_data_protocol.json').read_text())
    if protocol.get('grid_storage') == 'npy':
        return (np.load(data_dir / 'observed_cells.npy', mmap_mode='r'),
                np.load(data_dir / 'agent_ids.npy'))
    with np.load(data_dir / 'observed_grid.npz') as data:
        return data['cells'], data['agent_ids']


class RealGridSamples(Sequence):
    def __init__(self, dataset, max_agents=None, max_samples=None):
        self.dataset = dataset
        protocol = dataset.real_data_protocol
        for name in ['horizon_steps', 'past_event_len', 'future_event_slots']:
            if getattr(dataset, name) != protocol[name]:
                raise ValueError(f'{name} disagrees with the frozen real-data protocol')
        self.cells, self.agent_ids = load_observed_grid(dataset.data_dir, protocol)
        self.calendar = (np.load(dataset.data_dir / protocol['calendar_features'], mmap_mode='r')
                         if protocol.get('calendar_features') else None)
        cohort = dataset.test_agent_partition if dataset.split == 'test' else dataset.validation_agent_partition if dataset.split == 'val' else 'non_heldout'
        with np.load(dataset.data_dir/'window_indices.npz') as indices:
            key = f'{dataset.split}_{cohort}'
            stored_key = key if key in indices else legacy_window_key(dataset.split, cohort)
            if stored_key not in indices:
                raise ValueError(f'No frozen windows for {key}')
            self.indices = indices[stored_key]
        if max_agents is not None:
            keep = np.unique(self.indices[:,1])[:max_agents]
            self.indices = self.indices[np.isin(self.indices[:,1],keep)]
        if max_samples is not None:self.indices = self.indices[:max_samples]

    def __len__(self):return len(self.indices)

    def __getitem__(self, index):
        if isinstance(index, slice):return [self[i] for i in range(*index.indices(len(self)))]
        anchor, column = map(int, self.indices[index])
        lookback = int(self.dataset.real_data_protocol['lookback_steps'])
        start = anchor-lookback
        cells = self.cells[start:anchor+self.dataset.horizon_steps+1,column].tolist()
        if len(cells) != lookback+self.dataset.horizon_steps+1 or 0 in cells:
            raise ValueError('Frozen real-data window crosses a missing observation')
        # No older trajectory information reaches the event encoder, including
        # the elapsed dwell of a run which began before the lookback boundary.
        sequence = dict(cells=cells,agent_id=int(self.agent_ids[column]),start_step=start,timestamps=[])
        sample = self.dataset._make_sample(sequence,lookback)
        if self.calendar is not None:
            sample['time_of_day'].fill_(int(self.calendar[anchor, 0]))
            sample['day_of_week'].fill_(int(self.calendar[anchor, 1]))
        return sample

    def __iter__(self):
        for i in range(len(self)):yield self[i]
