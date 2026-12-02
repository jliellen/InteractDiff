from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from interactdiff.utils.agent_split import normalize_agent_split_metadata


def vocabulary_hash(data_dir):
    return hashlib.sha256((Path(data_dir) / "cell_vocabulary.csv").read_bytes()).hexdigest()


def rectangle_distance(a, b):
    """Minimum distance between metric axis-aligned boxes [xmin,ymin,xmax,ymax]."""
    a, b = np.asarray(a), np.asarray(b)
    delta = np.maximum(np.maximum(a[..., :2] - b[..., 2:], b[..., :2] - a[..., 2:]), 0)
    return np.linalg.norm(delta, axis=-1)


def load_rectangles(data_dir):
    data_dir = Path(data_dir)
    summary = json.loads((data_dir / "summary.json").read_text())
    bounds = summary["input"]["source_quadtree_summary"]["quadtree"]["root_bounds"]
    tokens, leaves, rects = [], [], []
    with (data_dir / "cell_vocabulary.csv").open() as handle:
        for row in csv.DictReader(handle):
            x0, y0, x1, y1 = [bounds[key] for key in ("min_x", "min_y", "max_x", "max_y")]
            for digit in row["leaf_id"].removeprefix("q"):
                mx, my = (x0+x1)/2, (y0+y1)/2
                if digit == "0": x1, y1 = mx, my
                elif digit == "1": x0, y1 = mx, my
                elif digit == "2": x1, y0 = mx, my
                elif digit == "3": x0, y0 = mx, my
                else: raise ValueError(f"Invalid quadtree digit {digit}")
            tokens.append(int(row["cell_token"]))
            leaves.append(row["leaf_id"])
            rects.append([x0,y0,x1,y1])
    order = np.argsort(tokens)
    return np.asarray(tokens)[order], np.asarray(leaves)[order], np.asarray(rects)[order]


def project_coordinates(xy, coordinate_system, reference_latitude=0.0):
    xy = np.asarray(xy, dtype=np.float64)
    if coordinate_system == "projected-meters":
        return xy
    if coordinate_system != "lonlat":
        raise ValueError("Specify projected-meters or lonlat explicitly")
    # Local equirectangular metric projection, fixed for the whole city.
    scale = np.array([np.cos(np.deg2rad(reference_latitude)), 1.0]) * (6371008.8 * np.pi / 180)
    return xy * scale


class ReachabilityCache:
    def __init__(self, tokens, indptr, indices, metadata):
        self.tokens = np.asarray(tokens, dtype=np.int32)
        self.indptr = np.asarray(indptr, dtype=np.int64)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.metadata = metadata
        self.rows = {int(token): idx for idx, token in enumerate(tokens)}

    def __getitem__(self, cell):
        row = self.rows[int(cell)]
        return self.indices[self.indptr[row]:self.indptr[row+1]]

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, tokens=self.tokens, indptr=self.indptr,
            indices=self.indices, metadata=json.dumps(self.metadata, sort_keys=True))
        path.with_suffix(".json").write_text(json.dumps(self.metadata, indent=2))

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            metadata = normalize_agent_split_metadata(json.loads(str(data["metadata"])))
            return cls(data["tokens"], data["indptr"], data["indices"], metadata)


def build_reachable_sets(tokens, rectangles, threshold, metadata=None):
    if threshold < 0 or not np.isfinite(threshold):
        raise ValueError("Invalid reachability threshold")
    centers = (rectangles[:, :2] + rectangles[:, 2:]) / 2
    half_diagonal = np.linalg.norm(rectangles[:, 2:] - rectangles[:, :2], axis=1) / 2
    tree = cKDTree(centers)
    destinations, indptr = [], [0]
    for row, (center, rect) in enumerate(zip(centers, rectangles)):
        # Center-radius query is a conservative superset; exact rectangle filter follows.
        candidates = np.asarray(tree.query_ball_point(center, threshold + half_diagonal[row] + half_diagonal.max()), dtype=int)
        distances = rectangle_distance(rect, rectangles[candidates])
        allowed = np.sort(tokens[candidates[(distances <= threshold) & (candidates != row)]])
        destinations.append(allowed.astype(np.int32))
        indptr.append(indptr[-1] + len(allowed))
    sizes = np.diff(indptr)
    stats = dict(metadata or {}, reachability_threshold=float(threshold), num_cells=len(tokens),
        mean_reachable_cells=float(sizes.mean()), median_reachable_cells=float(np.median(sizes)),
        p95_reachable_cells=float(np.quantile(sizes,.95)), max_reachable_cells=int(sizes.max()),
        zero_destination_fraction=float(np.mean(sizes == 0)), source_cell_excluded=True)
    return ReachabilityCache(tokens, indptr, np.concatenate(destinations), stats)
