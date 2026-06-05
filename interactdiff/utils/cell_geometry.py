from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Dict


def _centroid_from_leaf_id(leaf_id: str, root_bounds: dict) -> tuple[float, float]:
    if leaf_id.startswith("q"):
        digits = leaf_id[1:]
    else:
        digits = leaf_id
    min_x = float(root_bounds["min_x"])
    max_x = float(root_bounds["max_x"])
    min_y = float(root_bounds["min_y"])
    max_y = float(root_bounds["max_y"])
    for digit in digits:
        mid_x = (min_x + max_x) / 2.0
        mid_y = (min_y + max_y) / 2.0
        if digit == "0":
            max_x, max_y = mid_x, mid_y
        elif digit == "1":
            min_x, max_y = mid_x, mid_y
        elif digit == "2":
            max_x, min_y = mid_x, mid_y
        elif digit == "3":
            min_x, min_y = mid_x, mid_y
    return (min_x + max_x) / 2.0, (min_y + max_y) / 2.0


def load_cell_metadata(data_dir: str | Path) -> Dict[int, dict]:
    data_dir = Path(data_dir)
    summary_path = data_dir / "summary.json"
    if not summary_path.exists():
        summary_path = data_dir.parent / "summary.json"
    root_bounds = None
    if summary_path.exists():
        with summary_path.open("r") as f:
            summary = json.load(f)
        root_bounds = (
            summary.get("input", {})
            .get("source_quadtree_summary", {})
            .get("quadtree", {})
            .get("root_bounds")
        )
    metadata: Dict[int, dict] = {}
    with (data_dir / "cell_vocabulary.csv").open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            token = int(row["cell_token"])
            leaf_id = row["leaf_id"]
            meta = {"leaf_id": leaf_id}
            if root_bounds is not None:
                x, y = _centroid_from_leaf_id(leaf_id, root_bounds)
                meta["centroid_x"] = x
                meta["centroid_y"] = y
            metadata[token] = meta
    return metadata


class CellGeometry:
    def __init__(self, cell_metadata: Dict[int, dict]):
        self.cell_metadata = {int(k): v for k, v in cell_metadata.items()}

    def get_leaf_id(self, cell_id: int) -> str:
        return str(self.cell_metadata[int(cell_id)]["leaf_id"])

    def get_quadtree_parent(self, cell_id: int, levels: int = 1) -> str | None:
        leaf_id = self.get_leaf_id(cell_id)
        return quadtree_parent(leaf_id, levels=levels)

    def same_quadtree_parent(self, cell_id_a: int, cell_id_b: int, levels: int = 1) -> bool:
        if int(cell_id_a) == int(cell_id_b):
            return False
        parent_a = self.get_quadtree_parent(cell_id_a, levels=levels)
        parent_b = self.get_quadtree_parent(cell_id_b, levels=levels)
        return parent_a is not None and parent_a == parent_b

    def get_cell_centroid(self, cell_id: int) -> tuple[float, float]:
        meta = self.cell_metadata[int(cell_id)]
        return float(meta["centroid_x"]), float(meta["centroid_y"])

    def centroid_distance(self, cell_id_a: int, cell_id_b: int) -> float:
        ax, ay = self.get_cell_centroid(cell_id_a)
        bx, by = self.get_cell_centroid(cell_id_b)
        return ((ax - bx) ** 2 + (ay - by) ** 2) ** 0.5


_DEFAULT_GEOMETRY: CellGeometry | None = None


def set_default_geometry(geometry: CellGeometry) -> None:
    global _DEFAULT_GEOMETRY
    _DEFAULT_GEOMETRY = geometry


def normalize_leaf_id(leaf_id: str) -> str:
    return leaf_id[1:] if leaf_id.startswith("q") else leaf_id


def quadtree_parent(leaf_id: str, levels: int = 1) -> str | None:
    digits = normalize_leaf_id(leaf_id)
    levels = int(levels)
    if levels <= 0:
        return digits
    if len(digits) <= levels:
        return None
    return digits[:-levels]


def get_cell_centroid(cell_id: int) -> tuple[float, float]:
    if _DEFAULT_GEOMETRY is None:
        raise RuntimeError("No default CellGeometry has been configured")
    return _DEFAULT_GEOMETRY.get_cell_centroid(cell_id)


def centroid_distance(cell_id_a: int, cell_id_b: int) -> float:
    if _DEFAULT_GEOMETRY is None:
        return 0.0 if int(cell_id_a) == int(cell_id_b) else float("inf")
    return _DEFAULT_GEOMETRY.centroid_distance(cell_id_a, cell_id_b)


def get_quadtree_parent(cell_id: int, levels: int = 1) -> str | None:
    if _DEFAULT_GEOMETRY is None:
        return None
    return _DEFAULT_GEOMETRY.get_quadtree_parent(cell_id, levels=levels)


def same_quadtree_parent(cell_id_a: int, cell_id_b: int, levels: int = 1) -> bool:
    if _DEFAULT_GEOMETRY is None:
        return False
    return _DEFAULT_GEOMETRY.same_quadtree_parent(cell_id_a, cell_id_b, levels=levels)
