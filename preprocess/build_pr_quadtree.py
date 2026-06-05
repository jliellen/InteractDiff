#!/usr/bin/env python3
"""Build a Point-Region quadtree from simulator AgentStateTable snapshots.

The simulator records one point per agent at every logged timestep. By default,
this script builds one geometry-only 2D PR quadtree from the unique coordinates
observed in the selected time window. The tree's leaf cells are then used as the
spatial tokens for every timestamped agent snapshot.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
import re
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Iterable, TextIO


POINT_RE = re.compile(r"POINT \(([-0-9.]+) ([-0-9.]+)\)")
AGENT_STATE_STEM = "AgentStateTable"
AGENT_STATE_SUFFIX = "tsv"


@dataclass(frozen=True)
class SnapshotPoint:
    step: int
    timestamp: datetime
    agent_id: int
    x: float
    y: float
    current_mode: str
    current_unit: str


@dataclass(frozen=True)
class Bounds:
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @property
    def mid_x(self) -> float:
        return (self.min_x + self.max_x) / 2.0

    @property
    def mid_y(self) -> float:
        return (self.min_y + self.max_y) / 2.0

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def height(self) -> float:
        return self.max_y - self.min_y


@dataclass
class QuadNode:
    bounds: Bounds
    depth: int
    path: str = ""
    points: dict[tuple[float, float], int] = field(default_factory=dict)
    point_count: int = 0
    children: list["QuadNode"] | None = None

    @property
    def node_id(self) -> str:
        return node_id(self.path)

    @property
    def is_leaf(self) -> bool:
        return self.children is None

    def insert(self, point: SnapshotPoint, capacity: int, max_depth: int) -> None:
        self.insert_coord((point.x, point.y), 1, capacity, max_depth)

    def insert_coord(
        self,
        coord: tuple[float, float],
        count: int,
        capacity: int,
        max_depth: int,
    ) -> None:
        if self.children is not None:
            self.point_count += count
            self._child_for_coord(coord).insert_coord(coord, count, capacity, max_depth)
            return

        if self.point_count + count <= capacity or self.depth >= max_depth:
            self.points[coord] = self.points.get(coord, 0) + count
            self.point_count += count
            return

        self._subdivide()
        old_points = self.points
        old_count = self.point_count
        self.points = {}
        for old_coord, old_coord_count in old_points.items():
            self._child_for_coord(old_coord).insert_coord(
                old_coord, old_coord_count, capacity, max_depth
            )
        self._child_for_coord(coord).insert_coord(coord, count, capacity, max_depth)
        self.point_count = old_count + count

    def _subdivide(self) -> None:
        mid_x = self.bounds.mid_x
        mid_y = self.bounds.mid_y
        path = self.path
        self.children = [
            QuadNode(
                bounds=Bounds(self.bounds.min_x, self.bounds.min_y, mid_x, mid_y),
                depth=self.depth + 1,
                path=f"{path}0",
            ),
            QuadNode(
                bounds=Bounds(mid_x, self.bounds.min_y, self.bounds.max_x, mid_y),
                depth=self.depth + 1,
                path=f"{path}1",
            ),
            QuadNode(
                bounds=Bounds(self.bounds.min_x, mid_y, mid_x, self.bounds.max_y),
                depth=self.depth + 1,
                path=f"{path}2",
            ),
            QuadNode(
                bounds=Bounds(mid_x, mid_y, self.bounds.max_x, self.bounds.max_y),
                depth=self.depth + 1,
                path=f"{path}3",
            ),
        ]

    def _child_for_coord(self, coord: tuple[float, float]) -> "QuadNode":
        if self.children is None:
            raise RuntimeError("Leaf node has no children.")
        x, y = coord
        east = x >= self.bounds.mid_x
        north = y >= self.bounds.mid_y
        index = (1 if east else 0) + (2 if north else 0)
        return self.children[index]

    def leaf_for(self, point: SnapshotPoint) -> "QuadNode":
        node = self
        coord = (point.x, point.y)
        while node.children is not None:
            node = node._child_for_coord(coord)
        return node

    def count_points(self) -> int:
        return self.point_count

    def iter_nodes(self) -> Iterable["QuadNode"]:
        yield self
        if self.children is None:
            return
        for child in self.children:
            yield from child.iter_nodes()

    def iter_leaves(self) -> Iterable["QuadNode"]:
        if self.children is None:
            yield self
            return
        for child in self.children:
            yield from child.iter_leaves()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Build one Point-Region quadtree across an AgentStateTable window and "
            "write flattened node/point-assignment tables."
        )
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=Path("data/raw_run"),
        help="Simulator run directory containing logs/. Used when --log-dir is omitted.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="Directory containing AgentStateTable.tsv and archived chunks.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Default: <run-dir>/derived_pr_quadtree.",
    )
    parser.add_argument(
        "--skip-days",
        type=int,
        default=0,
        help="Number of initial whole simulation days to discard as warm-up.",
    )
    parser.add_argument(
        "--keep-days",
        type=int,
        default=None,
        help="Number of whole days to keep after skipping warm-up days.",
    )
    parser.add_argument(
        "--capacity",
        type=int,
        default=16,
        help=(
            "Maximum build points per leaf before subdivision. With the default "
            "unique_coords build mode, this counts unique coordinates, not repeated "
            "timestamped snapshots."
        ),
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=16,
        help="Maximum quadtree depth. Coincident points remain together at this depth.",
    )
    parser.add_argument(
        "--gzip",
        action="store_true",
        help="Write CSV outputs as .csv.gz.",
    )
    parser.add_argument(
        "--no-assignments",
        action="store_true",
        help="Only write quadtree nodes, not per-agent leaf assignments.",
    )
    parser.add_argument(
        "--max-timestamps",
        type=int,
        default=None,
        help="Process at most this many timestamps. Useful for small debug runs.",
    )
    parser.add_argument(
        "--build-mode",
        choices=("unique_coords", "weighted_snapshots"),
        default="unique_coords",
        help=(
            "How to build the tree. unique_coords inserts each distinct (x, y) once "
            "and is the default geometry-only tree. weighted_snapshots reproduces "
            "the old behavior where repeated visits increase subdivision pressure."
        ),
    )
    parser.add_argument(
        "--unique-coords",
        action="store_const",
        const="unique_coords",
        dest="build_mode",
        help="Alias for --build-mode unique_coords.",
    )
    parser.add_argument(
        "--weighted-snapshots",
        action="store_const",
        const="weighted_snapshots",
        dest="build_mode",
        help="Alias for --build-mode weighted_snapshots.",
    )
    return parser.parse_args()


def parse_dt(raw: str) -> datetime:
    return datetime.fromisoformat(raw.strip())


def parse_point(raw: str) -> tuple[float, float]:
    match = POINT_RE.fullmatch(raw.strip())
    if match is None:
        raise ValueError(f"Unsupported POINT geometry: {raw}")
    return float(match.group(1)), float(match.group(2))


def rolling_index(path: Path) -> tuple[str, int]:
    match = re.search(
        rf"{re.escape(AGENT_STATE_STEM)}-(\d+)\.{re.escape(AGENT_STATE_SUFFIX)}\.zip$",
        path.name,
    )
    if match is None:
        return (str(path.parent), 0)
    return (str(path.parent), int(match.group(1)))


def agent_state_sources(log_dir: Path) -> list[Path]:
    archived = sorted(
        log_dir.glob(f"*/{AGENT_STATE_STEM}-*.{AGENT_STATE_SUFFIX}.zip"),
        key=rolling_index,
    )
    current = log_dir / f"{AGENT_STATE_STEM}.{AGENT_STATE_SUFFIX}"
    sources = list(archived)
    if current.exists():
        sources.append(current)
    if not sources:
        raise RuntimeError(f"No {AGENT_STATE_STEM} sources found under {log_dir}")
    return sources


def iter_lines(paths: list[Path]) -> Iterable[str]:
    for path in paths:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as zf:
                inner_name = zf.namelist()[0]
                with zf.open(inner_name) as handle:
                    for raw_line in handle:
                        yield raw_line.decode("utf-8")
        else:
            with path.open() as handle:
                for raw_line in handle:
                    yield raw_line


def parse_snapshot_line(raw_line: str) -> SnapshotPoint | None:
    if raw_line.startswith("step\t") or not raw_line.strip():
        return None

    parts = raw_line.rstrip("\n").split("\t")
    if len(parts) < 8:
        return None

    x, y = parse_point(parts[2])
    return SnapshotPoint(
        step=int(parts[0]),
        timestamp=parse_dt(parts[1]),
        agent_id=int(parts[3]),
        x=x,
        y=y,
        current_mode=parts[6],
        current_unit=parts[7],
    )


def iter_snapshots(paths: list[Path]) -> Iterable[SnapshotPoint]:
    for raw_line in iter_lines(paths):
        snapshot = parse_snapshot_line(raw_line)
        if snapshot is not None:
            yield snapshot


def build_time_window(
    first_timestamp: datetime, skip_days: int, keep_days: int | None
) -> tuple[datetime, datetime | None]:
    window_start = datetime.combine(first_timestamp.date(), dt_time.min) + timedelta(
        days=skip_days
    )
    window_end = None
    if keep_days is not None:
        window_end = window_start + timedelta(days=keep_days)
    return window_start, window_end


def in_window(
    snapshot: SnapshotPoint, window_start: datetime, window_end: datetime | None
) -> bool:
    if snapshot.timestamp < window_start:
        return False
    if window_end is not None and snapshot.timestamp >= window_end:
        return False
    return True


def iter_window_snapshots(
    paths: list[Path],
    window_start: datetime,
    window_end: datetime | None,
    max_timestamps: int | None = None,
) -> Iterable[SnapshotPoint]:
    current_key: tuple[int, datetime] | None = None
    emitted_timestamps = 0

    for snapshot in iter_snapshots(paths):
        if window_end is not None and snapshot.timestamp >= window_end:
            break
        if not in_window(snapshot, window_start, window_end):
            continue

        key = (snapshot.step, snapshot.timestamp)
        if current_key is None:
            current_key = key
        elif key != current_key:
            emitted_timestamps += 1
            if max_timestamps is not None and emitted_timestamps >= max_timestamps:
                return
            current_key = key

        yield snapshot


def compute_root_bounds(
    paths: list[Path],
    window_start: datetime,
    window_end: datetime | None,
    max_timestamps: int | None,
) -> tuple[Bounds, dict[str, float | int | str | None]]:
    min_x = math.inf
    min_y = math.inf
    max_x = -math.inf
    max_y = -math.inf
    rows = 0
    timestamps: set[datetime] = set()
    first_seen: datetime | None = None
    last_seen: datetime | None = None

    for snapshot in iter_window_snapshots(paths, window_start, window_end, max_timestamps):
        rows += 1
        timestamps.add(snapshot.timestamp)
        min_x = min(min_x, snapshot.x)
        min_y = min(min_y, snapshot.y)
        max_x = max(max_x, snapshot.x)
        max_y = max(max_y, snapshot.y)
        first_seen = snapshot.timestamp if first_seen is None else min(first_seen, snapshot.timestamp)
        last_seen = snapshot.timestamp if last_seen is None else max(last_seen, snapshot.timestamp)

    if rows == 0:
        raise RuntimeError("No AgentStateTable rows found in the requested time window.")

    width = max_x - min_x
    height = max_y - min_y
    side = max(width, height)
    if side <= 0:
        side = 1.0
    padding = max(side * 0.001, 1.0)
    side += 2.0 * padding
    center_x = (min_x + max_x) / 2.0
    center_y = (min_y + max_y) / 2.0
    half = side / 2.0
    root_bounds = Bounds(center_x - half, center_y - half, center_x + half, center_y + half)

    return root_bounds, {
        "rows": rows,
        "timestamps": len(timestamps),
        "first_timestamp": None if first_seen is None else first_seen.isoformat(),
        "last_timestamp": None if last_seen is None else last_seen.isoformat(),
        "raw_bounds": {
            "min_x": min_x,
            "min_y": min_y,
            "max_x": max_x,
            "max_y": max_y,
        },
    }


def node_id(path: str) -> str:
    return "root" if path == "" else f"q{path}"


def parent_id(path: str) -> str:
    if path == "":
        return ""
    return node_id(path[:-1])


def quadrant_label(path: str) -> str:
    if path == "":
        return "root"
    return {
        "0": "SW",
        "1": "SE",
        "2": "NW",
        "3": "NE",
    }[path[-1]]


def build_tree(
    paths: list[Path],
    window_start: datetime,
    window_end: datetime | None,
    max_timestamps: int | None,
    root_bounds: Bounds,
    capacity: int,
    max_depth: int,
    build_mode: str,
) -> tuple[QuadNode, dict[str, int | str]]:
    root = QuadNode(bounds=root_bounds, depth=0)
    seen_coords: set[tuple[float, float]] = set()
    scanned = 0
    inserted = 0
    skipped_duplicates = 0

    for scanned, point in enumerate(
        iter_window_snapshots(paths, window_start, window_end, max_timestamps),
        start=1,
    ):
        coord = (point.x, point.y)
        if build_mode == "unique_coords":
            if coord in seen_coords:
                skipped_duplicates += 1
            else:
                seen_coords.add(coord)
                root.insert_coord(coord, 1, capacity, max_depth)
                inserted += 1
        elif build_mode == "weighted_snapshots":
            root.insert(point, capacity, max_depth)
            inserted += 1
        else:
            raise ValueError(f"Unsupported build mode: {build_mode}")

        if scanned % 1_000_000 == 0:
            if build_mode == "unique_coords":
                print(
                    "Scanned "
                    f"{scanned} snapshots; inserted {inserted} unique coordinates "
                    "into shared PR quadtree",
                    flush=True,
                )
            else:
                print(
                    f"Inserted {inserted} weighted snapshots into shared PR quadtree",
                    flush=True,
                )

    return root, {
        "mode": build_mode,
        "scanned_snapshots": scanned,
        "inserted_points": inserted,
        "unique_coordinates": (
            inserted if build_mode == "unique_coords" else "not_tracked"
        ),
        "skipped_duplicate_snapshots": skipped_duplicates,
    }


def iter_timestamp_groups(
    paths: list[Path],
    window_start: datetime,
    window_end: datetime | None,
    max_timestamps: int | None,
) -> Iterable[list[SnapshotPoint]]:
    current_key: tuple[int, datetime] | None = None
    current_points: list[SnapshotPoint] = []
    emitted = 0

    for snapshot in iter_snapshots(paths):
        if window_end is not None and snapshot.timestamp >= window_end:
            break
        if not in_window(snapshot, window_start, window_end):
            continue
        key = (snapshot.step, snapshot.timestamp)
        if current_key is None:
            current_key = key
        elif key != current_key:
            yield current_points
            emitted += 1
            if max_timestamps is not None and emitted >= max_timestamps:
                return
            current_key = key
            current_points = []
        current_points.append(snapshot)

    if current_points and (max_timestamps is None or emitted < max_timestamps):
        yield current_points


def open_output(path: Path, use_gzip: bool) -> TextIO:
    if use_gzip:
        return gzip.open(path, "wt", newline="")
    return path.open("w", newline="")


def write_nodes(
    writer: csv.writer,
    tree_index: int,
    root: QuadNode,
) -> int:
    count = 0
    for node in root.iter_nodes():
        count += 1
        writer.writerow(
            [
                tree_index,
                node.node_id,
                parent_id(node.path),
                node.depth,
                node.path,
                quadrant_label(node.path),
                format_float(node.bounds.min_x),
                format_float(node.bounds.min_y),
                format_float(node.bounds.max_x),
                format_float(node.bounds.max_y),
                int(node.is_leaf),
                node.count_points(),
            ]
        )
    return count


def write_assignments(
    writer: csv.writer,
    paths: list[Path],
    window_start: datetime,
    window_end: datetime | None,
    max_timestamps: int | None,
    root: QuadNode,
) -> int:
    count = 0
    for point in iter_window_snapshots(paths, window_start, window_end, max_timestamps):
        leaf = root.leaf_for(point)
        count += 1
        writer.writerow(
            [
                point.step,
                point.timestamp.isoformat(),
                point.agent_id,
                format_float(point.x),
                format_float(point.y),
                point.current_mode,
                point.current_unit,
                leaf.node_id,
                leaf.depth,
                format_float(leaf.bounds.min_x),
                format_float(leaf.bounds.min_y),
                format_float(leaf.bounds.max_x),
                format_float(leaf.bounds.max_y),
            ]
        )
        if count % 1_000_000 == 0:
            print(
                f"Wrote {count} shared-tree point assignments",
                flush=True,
            )
    return count


def format_float(value: float) -> str:
    return f"{value:.10f}".rstrip("0").rstrip(".")


def write_readme(
    output_dir: Path,
    nodes_path: Path,
    assignments_path: Path | None,
    build_mode: str,
) -> None:
    assignment_text = (
        f"- `{assignments_path.name}` maps each original agent point to its leaf node.\n"
        if assignments_path is not None
        else "- Per-agent leaf assignments were skipped with `--no-assignments`.\n"
    )
    if build_mode == "unique_coords":
        build_text = (
            "The quadtree geometry was built from unique `(x, y)` coordinates only. "
            "Repeated visits do not affect subdivision, but every timestamped "
            "snapshot is still assigned to a leaf cell."
        )
    else:
        build_text = (
            "The quadtree geometry was built from weighted timestamped snapshots. "
            "Repeated visits increase subdivision pressure."
        )

    readme = f"""# PR Quadtree Dataset

This directory was generated from `AgentStateTable` snapshots.

Files:
- `{nodes_path.name}` stores the full shared PR quadtree node table.
{assignment_text}- `summary.json` stores the run window, root bounds, and row counts.

The selected window has one 2D quadtree. Node ids such as `q013` therefore refer
to the same leaf cell for the whole dataset and can be used as spatial tokens.

{build_text}

Quadrant path digits:
- `0`: southwest
- `1`: southeast
- `2`: northwest
- `3`: northeast

This index is point-based. Agent trajectories can be derived separately from the
shared leaf assignments when the analysis needs trip or episode semantics.
"""
    (output_dir / "README.md").write_text(readme)


def main() -> None:
    args = parse_args()
    if args.capacity < 1:
        raise ValueError("--capacity must be at least 1")
    if args.max_depth < 1:
        raise ValueError("--max-depth must be at least 1")

    run_dir = args.run_dir.resolve()
    log_dir = args.log_dir.resolve() if args.log_dir else run_dir / "logs"
    output_dir = args.output_dir.resolve() if args.output_dir else run_dir / "derived_pr_quadtree"
    output_dir.mkdir(parents=True, exist_ok=True)

    paths = agent_state_sources(log_dir)
    first_snapshot = next(iter_snapshots(paths), None)
    if first_snapshot is None:
        raise RuntimeError(f"No AgentStateTable rows found under {log_dir}")

    window_start, window_end = build_time_window(
        first_snapshot.timestamp, args.skip_days, args.keep_days
    )
    print("Computing shared quadtree root bounds", flush=True)
    root_bounds, input_summary = compute_root_bounds(
        paths, window_start, window_end, args.max_timestamps
    )
    print(
        f"Building one shared PR quadtree for the selected window "
        f"using build mode: {args.build_mode}",
        flush=True,
    )
    tree, build_summary = build_tree(
        paths,
        window_start,
        window_end,
        args.max_timestamps,
        root_bounds,
        args.capacity,
        args.max_depth,
        args.build_mode,
    )

    csv_suffix = ".csv.gz" if args.gzip else ".csv"
    nodes_path = output_dir / f"pr_quadtree_nodes{csv_suffix}"
    assignments_path = None if args.no_assignments else output_dir / f"pr_quadtree_assignments{csv_suffix}"

    tree_count = 1
    assignment_count = 0
    leaves = list(tree.iter_leaves())
    max_observed_depth = max((leaf.depth for leaf in leaves), default=0)
    max_leaf_points = max((leaf.count_points() for leaf in leaves), default=0)

    with open_output(nodes_path, args.gzip) as node_handle:
        node_writer = csv.writer(node_handle)
        node_writer.writerow(
            [
                "tree_id",
                "node_id",
                "parent_id",
                "depth",
                "quadrant_path",
                "quadrant",
                "min_x",
                "min_y",
                "max_x",
                "max_y",
                "is_leaf",
                "point_count",
            ]
        )
        node_count = write_nodes(node_writer, tree_count, tree)

        assignment_handle = (
            None if assignments_path is None else open_output(assignments_path, args.gzip)
        )
        try:
            assignment_writer = None
            if assignment_handle is not None:
                assignment_writer = csv.writer(assignment_handle)
                assignment_writer.writerow(
                    [
                        "step",
                        "simulation_time",
                        "agent_id",
                        "x",
                        "y",
                        "current_mode",
                        "current_unit",
                        "leaf_id",
                        "leaf_depth",
                        "leaf_min_x",
                        "leaf_min_y",
                        "leaf_max_x",
                        "leaf_max_y",
                    ]
                )
                assignment_count += write_assignments(
                    assignment_writer,
                    paths,
                    window_start,
                    window_end,
                    args.max_timestamps,
                    tree,
                )
        finally:
            if assignment_handle is not None:
                assignment_handle.close()

    summary = {
        "source_log_dir": str(log_dir),
        "output_dir": str(output_dir),
        "agent_state_sources": [str(path) for path in paths],
        "usable_window": {
            "start": window_start.isoformat(),
            "end": None if window_end is None else window_end.isoformat(),
            "skip_days": args.skip_days,
            "keep_days": args.keep_days,
        },
        "processing": {
            "max_timestamps": args.max_timestamps,
            "write_assignments": not args.no_assignments,
            "gzip_csv": args.gzip,
        },
        "quadtree": {
            "type": "point-region",
            "scope": "full_window",
            "build_mode": args.build_mode,
            "capacity": args.capacity,
            "max_depth": args.max_depth,
            "max_observed_depth": max_observed_depth,
            "max_leaf_points": max_leaf_points,
            "root_bounds": {
                "min_x": root_bounds.min_x,
                "min_y": root_bounds.min_y,
                "max_x": root_bounds.max_x,
                "max_y": root_bounds.max_y,
            },
            "quadrant_digits": {
                "0": "southwest",
                "1": "southeast",
                "2": "northwest",
                "3": "northeast",
            },
        },
        "tree_build": build_summary,
        "input": input_summary,
        "output": {
            "trees": tree_count,
            "nodes": node_count,
            "assignments": assignment_count,
            "nodes_file": nodes_path.name,
            "assignments_file": None if assignments_path is None else assignments_path.name,
        },
    }
    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    write_readme(output_dir, nodes_path, assignments_path, args.build_mode)

    print(f"Wrote {tree_count} shared PR quadtree to {output_dir}")
    print(f"Nodes: {node_count}")
    print(f"Tree build points: {build_summary['inserted_points']}")
    if assignments_path is not None:
        print(f"Assignments: {assignment_count}")


if __name__ == "__main__":
    main()
