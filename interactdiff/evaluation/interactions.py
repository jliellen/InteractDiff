"""Location-aware scores for deterministic interaction forecasts."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from interactdiff.utils.interaction import _merge_steps, interaction_identity, sort_interaction_order
from interactdiff.utils.metrics import _count_inversions, _spearman_from_true_positions, matched_episode_order

METRICS_VERSION = 5
ORDER_PROTOCOL = ('within-window one-to-one matching by identity and shared correct time steps; '
                  'strict ranks by episode start; Kendall pair-weighted; Spearman window mean')


def events_from_edges(edges):
    grouped = defaultdict(list)
    for u, v, step, relation, cu, cv in edges:
        key = (u, v, relation, cu, cv) if u < v else (v, u, relation, cv, cu)
        grouped[key].append(step)
    events = []
    for (u, v, relation, cu, cv), steps in grouped.items():
        for first, last in _merge_steps(sorted(set(steps))):
            events.append(dict(agent_u=u, agent_v=v, interaction_type=relation, cell_u=cu, cell_v=cv,
                               start_step=first, end_step=last, duration_steps=last-first+1))
    return sort_interaction_order(events)


def edge_set(events):
    edges = set()
    for event in events:
        u, v, relation, cu, cv = interaction_identity(event)
        if cu < 0 or cv < 0:
            raise ValueError('Location-aware evaluation requires a cell for each agent')
        edges.update((u, v, t, relation, cu, cv)
                     for t in range(event['start_step'], event['end_step']+1))
    return edges


@dataclass
class _WindowScores:
    predicted_steps: int = 0
    true_steps: int = 0
    correct_steps: int = 0
    matched_episodes: int = 0
    true_episodes: int = 0
    eligible_windows: int = 0
    comparison_pairs: int = 0
    discordant_pairs: int = 0
    spearman_sum: float = 0.0

    def add(self, predicted, truth, counts):
        tp, p, g = counts
        self.correct_steps += tp
        self.predicted_steps += p
        self.true_steps += g
        self.true_episodes += len(truth)
        matched = matched_episode_order(predicted, truth)
        n = len(matched)
        self.matched_episodes += n
        if n >= 2:
            self.eligible_windows += 1
            self.comparison_pairs += n * (n-1) // 2
            self.discordant_pairs += _count_inversions(matched)
            self.spearman_sum += _spearman_from_true_positions(matched)

    def result(self):
        p, g, tp = self.predicted_steps, self.true_steps, self.correct_steps
        pairs = self.comparison_pairs
        return dict(precision=tp/p if p else 0.0, recall=tp/g if g else 0.0,
                    f1=2*tp/(p+g) if p+g else 0.0, true_positive=tp, num_predicted=p, num_true=g,
                    order_matched_count=self.matched_episodes, order_true_episode_count=self.true_episodes,
                    order_eligible_windows=self.eligible_windows, order_comparison_pairs=pairs,
                    order_kendall_tau=(pairs-2*self.discordant_pairs)/pairs if pairs else None,
                    order_spearman_rho=self.spearman_sum/self.eligible_windows if self.eligible_windows else None)


class InteractionMetrics:
    """Accumulate within-window comparisons and discard each window's events after scoring."""

    def __init__(self, relations=('strong', 'weak')):
        self.scores = {relation: _WindowScores() for relation in relations}
        self.num_windows = self.candidate_steps = 0

    def observe(self, anchor, agents, pred_events, truth_events, horizon):
        self.num_windows += 1
        self.candidate_steps += len(agents)*(len(agents)-1)//2*horizon
        for relation, scores in self.scores.items():
            pred = [e for e in pred_events if relation == 'all' or e['interaction_type'] == relation]
            truth = [e for e in truth_events if relation == 'all' or e['interaction_type'] == relation]
            ps, gs = edge_set(pred), edge_set(truth)
            scores.add(events_from_edges(ps), events_from_edges(gs), (len(ps & gs), len(ps), len(gs)))

    def result(self):
        result = dict(metrics_version=METRICS_VERSION, order_protocol=ORDER_PROTOCOL, interaction_metric_scope='location',
                      num_windows=self.num_windows, num_candidate_pair_steps=self.candidate_steps)
        for relation, scores in self.scores.items():
            prefix = f"{relation}_location_"
            result.update({prefix+key: value for key, value in scores.result().items()})
        return result
