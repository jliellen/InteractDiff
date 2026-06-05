#!/usr/bin/env python3
"""Build agent trajectories as sequences of PR-quadtree leaf cells.

The input assignment table is already ordered by simulation time. This script
streams it once and keeps only one active trajectory builder per agent, so it can
handle large runs without loading the 25M+ assignment rows into memory.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Iterable, TextIO


@dataclass(frozen=True)
class Assignment:
    step: int
    timestamp: datetime
    agent_id: int
    leaf_id: str
    current_mode: str
    current_unit: str


@dataclass
class CellVocabulary:
    tokens: dict[str, int] = field(default_factory=dict)

    def token(self, leaf_id: str) -> int:
        value = self.tokens.get(leaf_id)
        if value is None:
            value = len(self.tokens) + 1
            self.tokens[leaf_id] = value
        return value

    def write(self, output_dir: Path) -> None:
        path = output_dir / "cell_vocabulary.csv"
        with path.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["cell_token", "leaf_id"])
            for leaf_id, token in sorted(self.tokens.items(), key=lambda item: item[1]):
                writer.writerow([token, leaf_id])


@dataclass
class CellRun:
    run_index: int
    leaf_id: str
    cell_token: int
    start_step: int
    end_step: int
    start_time: datetime
    end_time: datetime
    observations: int


@dataclass
class TrajectoryBuilder:
    trajectory_id: int
    agent_id: int
    segment_index: int
    segment_label: str
    start_step: int
    start_time: datetime
    current_leaf_id: str
    current_cell_token: int
    sequence_format: str
    run_start_step: int
    run_start_time: datetime
    run_observations: int = 0
    run_index: int = 0
    end_step: int = 0
    end_time: datetime | None = None
    observations: int = 0
    transitions: int = 0
    unique_tokens: set[int] = field(default_factory=set)
    rle_parts: list[str] = field(default_factory=list)
    plain_parts: list[str] = field(default_factory=list)

    @classmethod
    def start(
        cls,
        trajectory_id: int,
        agent_id: int,
        segment_index: int,
        segment_label: str,
        assignment: Assignment,
        cell_token: int,
        sequence_format: str,
    ) -> "TrajectoryBuilder":
        builder = cls(
            trajectory_id=trajectory_id,
            agent_id=agent_id,
            segment_index=segment_index,
            segment_label=segment_label,
            start_step=assignment.step,
            start_time=assignment.timestamp,
            current_leaf_id=assignment.leaf_id,
            current_cell_token=cell_token,
            sequence_format=sequence_format,
            run_start_step=assignment.step,
            run_start_time=assignment.timestamp,
        )
        builder.append(assignment, cell_token)
        return builder

    def append(self, assignment: Assignment, cell_token: int) -> CellRun | None:
        closed_run = None
        if self.observations > 0 and assignment.leaf_id != self.current_leaf_id:
            closed_run = self.close_current_run()
            self.transitions += 1
            self.current_leaf_id = assignment.leaf_id
            self.current_cell_token = cell_token
            self.run_start_step = assignment.step
            self.run_start_time = assignment.timestamp
            self.run_observations = 0

        self.observations += 1
        self.run_observations += 1
        self.end_step = assignment.step
        self.end_time = assignment.timestamp
        self.unique_tokens.add(cell_token)
        return closed_run

    def close_current_run(self) -> CellRun:
        self.run_index += 1
        run = CellRun(
            run_index=self.run_index,
            leaf_id=self.current_leaf_id,
            cell_token=self.current_cell_token,
            start_step=self.run_start_step,
            end_step=self.end_step,
            start_time=self.run_start_time,
            end_time=self.end_time or self.run_start_time,
            observations=self.run_observations,
        )
        if self.sequence_format in {"rle", "both"}:
            self.rle_parts.append(f"{run.cell_token}:{run.observations}")
        if self.sequence_format in {"plain", "both"}:
            self.plain_parts.extend([str(run.cell_token)] * run.observations)
        return run

    def finish(self) -> CellRun:
        return self.close_current_run()

    def rle_sequence(self) -> str:
        return " ".join(self.rle_parts)

    def plain_sequence(self) -> str:
        return " ".join(self.plain_parts)


@dataclass
class AgentState:
    builder: TrajectoryBuilder | None = None
    segment_count: int = 0
    previous_mode: str | None = None
    previous_timestamp: datetime | None = None


class SqliteWriter:
    def __init__(self, path: Path, batch_size: int) -> None:
        self.path = path
        self.batch_size = batch_size
        self.connection = sqlite3.connect(path)
        self.run_rows: list[tuple] = []
        self.trajectory_rows: list[tuple] = []
        self._init_db()

    def _init_db(self) -> None:
        cursor = self.connection.cursor()
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA synchronous=NORMAL")
        cursor.execute("PRAGMA temp_store=MEMORY")
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS trajectories (
                trajectory_id INTEGER PRIMARY KEY,
                agent_id INTEGER NOT NULL,
                segment_index INTEGER NOT NULL,
                segment_label TEXT NOT NULL,
                start_step INTEGER NOT NULL,
                end_step INTEGER NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL,
                observations INTEGER NOT NULL,
                transitions INTEGER NOT NULL,
                unique_cells INTEGER NOT NULL,
                rle_cell_tokens TEXT NOT NULL,
                plain_cell_tokens TEXT
            )
            """
        )
        cursor.execute(
            """
            CREATE TABLE IF NOT EXISTS cell_runs (
                trajectory_id INTEGER NOT NULL,
                agent_id INTEGER NOT NULL,
                segment_index INTEGER NOT NULL,
                segment_label TEXT NOT NULL,
                run_index INTEGER NOT NULL,
                leaf_id TEXT NOT NULL,
                cell_token INTEGER NOT NULL,
                start_step INTEGER NOT NULL,
                end_step INTEGER NOT NULL,
                start_time TEXT NOT NULL,
                end_time TEXT NOT NULL,
                observations INTEGER NOT NULL,
                PRIMARY KEY (trajectory_id, run_index)
            )
            """
        )
        self.connection.commit()

    def add_run(self, row: tuple) -> None:
        self.run_rows.append(row)
        if len(self.run_rows) >= self.batch_size:
            self.flush_runs()

    def add_trajectory(self, row: tuple) -> None:
        self.trajectory_rows.append(row)
        if len(self.trajectory_rows) >= self.batch_size:
            self.flush_trajectories()

    def flush_runs(self) -> None:
        if not self.run_rows:
            return
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO cell_runs (
                trajectory_id, agent_id, segment_index, segment_label, run_index,
                leaf_id, cell_token, start_step, end_step, start_time, end_time,
                observations
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            self.run_rows,
        )
        self.run_rows = []
        self.connection.commit()

    def flush_trajectories(self) -> None:
        if not self.trajectory_rows:
            return
        self.connection.executemany(
            """
            INSERT OR REPLACE INTO trajectories (
                trajectory_id, agent_id, segment_index, segment_label,
                start_step, end_step, start_time, end_time, observations,
                transitions, unique_cells, rle_cell_tokens, plain_cell_tokens
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            self.trajectory_rows,
        )
        self.trajectory_rows = []
        self.connection.commit()

    def close(self) -> None:
        self.flush_runs()
        self.flush_trajectories()
        cursor = self.connection.cursor()
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_cell_runs_agent ON cell_runs(agent_id)")
        cursor.execute(
            "CREATE INDEX IF NOT EXISTS idx_cell_runs_trajectory ON cell_runs(trajectory_id, run_index)"
        )
        cursor.execute("CREATE INDEX IF NOT EXISTS idx_trajectories_agent ON trajectories(agent_id)")
        self.connection.commit()
        self.connection.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert PR-quadtree point assignments into agent trajectories as "
            "ordered sequences of quadtree leaf cells."
        )
    )
    parser.add_argument(
        "--quadtree-dir",
        type=Path,
        default=Path("data/raw_run/derived_pr_quadtree"),
        help="Directory containing pr_quadtree_assignments.csv(.gz).",
    )
    parser.add_argument(
        "--assignments",
        type=Path,
        default=None,
        help="Assignment CSV path. Default: <quadtree-dir>/pr_quadtree_assignments.csv.gz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Default: <quadtree-dir>/cell_trajectories",
    )
    parser.add_argument(
        "--segment-mode",
        choices=["full", "daily", "home-to-home"],
        default="full",
        help=(
            "full: one trajectory per agent; daily: one per agent per date; "
            "home-to-home: first leave-home event until next day's leave-home event."
        ),
    )
    parser.add_argument(
        "--home-mode",
        default="AtHome",
        help="current_mode value treated as home for home-to-home segmentation.",
    )
    parser.add_argument(
        "--sequence-format",
        choices=["rle", "plain", "both", "none"],
        default="rle",
        help=(
            "Sequence columns in trajectories.csv. RLE uses token:count pairs. "
            "cell_runs.csv is always written and is the normalized sequence table."
        ),
    )
    parser.add_argument(
        "--gzip",
        action="store_true",
        help="Write CSV outputs as .csv.gz.",
    )
    parser.add_argument(
        "--sqlite",
        action="store_true",
        help="Also write trajectories.sqlite with trajectories and cell_runs tables.",
    )
    parser.add_argument(
        "--sqlite-batch-size",
        type=int,
        default=10000,
        help="Rows per SQLite insert batch.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Process at most this many assignment rows. Useful for small debug runs.",
    )
    parser.add_argument(
        "--window-start",
        type=str,
        default=None,
        help=(
            "Optional inclusive ISO timestamp filter, e.g. 2019-07-08T00:00:00. "
            "Rows before this time are skipped."
        ),
    )
    parser.add_argument(
        "--window-end",
        type=str,
        default=None,
        help=(
            "Optional exclusive ISO timestamp filter, e.g. 2019-08-07T00:00:00. "
            "Rows at or after this time are skipped."
        ),
    )
    return parser.parse_args()


def open_input(path: Path) -> TextIO:
    if path.suffix == ".gz":
        return gzip.open(path, "rt", newline="")
    return path.open(newline="")


def open_output(path: Path, use_gzip: bool) -> TextIO:
    if use_gzip:
        return gzip.open(path, "wt", newline="")
    return path.open("w", newline="")


def parse_assignment(row: dict[str, str]) -> Assignment:
    return Assignment(
        step=int(row["step"]),
        timestamp=datetime.fromisoformat(row["simulation_time"]),
        agent_id=int(row["agent_id"]),
        leaf_id=row["leaf_id"],
        current_mode=row.get("current_mode", ""),
        current_unit=row.get("current_unit", ""),
    )


def parse_optional_datetime(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    return datetime.fromisoformat(raw)


def iter_assignments(
    path: Path,
    max_rows: int | None,
    window_start: datetime | None,
    window_end: datetime | None,
) -> Iterable[Assignment]:
    with open_input(path) as handle:
        reader = csv.DictReader(handle)
        for index, row in enumerate(reader, start=1):
            if max_rows is not None and index > max_rows:
                return
            assignment = parse_assignment(row)
            if window_start is not None and assignment.timestamp < window_start:
                continue
            if window_end is not None and assignment.timestamp >= window_end:
                continue
            yield assignment


def segment_label(mode: str, assignment: Assignment) -> str:
    if mode == "full":
        return "full"
    if mode == "daily":
        return assignment.timestamp.date().isoformat()
    return f"home_to_home_from_{assignment.timestamp.date().isoformat()}"


def should_start_home_to_home(
    assignment: Assignment, state: AgentState, home_mode: str
) -> bool:
    is_home = assignment.current_mode == home_mode
    if state.previous_mode is None:
        return not is_home
    return state.previous_mode == home_mode and not is_home


def should_split_home_to_home(
    assignment: Assignment, state: AgentState, home_mode: str
) -> bool:
    if state.builder is None:
        return False
    if not should_start_home_to_home(assignment, state, home_mode):
        return False
    return assignment.timestamp.date() > state.builder.start_time.date()


def should_split_daily(assignment: Assignment, state: AgentState) -> bool:
    if state.builder is None:
        return False
    return assignment.timestamp.date() != state.builder.start_time.date()


def trajectory_row(
    builder: TrajectoryBuilder, sequence_format: str
) -> tuple:
    plain = builder.plain_sequence() if sequence_format in {"plain", "both"} else ""
    rle = builder.rle_sequence() if sequence_format in {"rle", "both"} else ""
    return (
        builder.trajectory_id,
        builder.agent_id,
        builder.segment_index,
        builder.segment_label,
        builder.start_step,
        builder.end_step,
        builder.start_time.isoformat(),
        (builder.end_time or builder.start_time).isoformat(),
        builder.observations,
        builder.transitions,
        len(builder.unique_tokens),
        rle,
        plain,
    )


def run_row(builder: TrajectoryBuilder, run: CellRun) -> tuple:
    return (
        builder.trajectory_id,
        builder.agent_id,
        builder.segment_index,
        builder.segment_label,
        run.run_index,
        run.leaf_id,
        run.cell_token,
        run.start_step,
        run.end_step,
        run.start_time.isoformat(),
        run.end_time.isoformat(),
        run.observations,
    )


def start_builder(
    assignment: Assignment,
    state: AgentState,
    trajectory_id: int,
    vocab: CellVocabulary,
    mode: str,
    sequence_format: str,
) -> TrajectoryBuilder:
    state.segment_count += 1
    token = vocab.token(assignment.leaf_id)
    return TrajectoryBuilder.start(
        trajectory_id=trajectory_id,
        agent_id=assignment.agent_id,
        segment_index=state.segment_count,
        segment_label=segment_label(mode, assignment),
        assignment=assignment,
        cell_token=token,
        sequence_format=sequence_format,
    )


def write_run(
    run_writer: csv.writer,
    sqlite_writer: SqliteWriter | None,
    builder: TrajectoryBuilder,
    run: CellRun,
) -> None:
    row = run_row(builder, run)
    run_writer.writerow(row)
    if sqlite_writer is not None:
        sqlite_writer.add_run(row)


def finish_builder(
    trajectory_writer: csv.writer,
    run_writer: csv.writer,
    sqlite_writer: SqliteWriter | None,
    builder: TrajectoryBuilder,
    sequence_format: str,
) -> int:
    final_run = builder.finish()
    write_run(run_writer, sqlite_writer, builder, final_run)
    row = trajectory_row(builder, sequence_format)
    trajectory_writer.writerow(row)
    if sqlite_writer is not None:
        sqlite_writer.add_trajectory(row)
    return 1


def write_readme(output_dir: Path, trajectories_path: Path, runs_path: Path, sqlite_path: Path | None) -> None:
    sqlite_text = (
        f"- `{sqlite_path.name}` stores the same trajectory and run tables in SQLite.\n"
        if sqlite_path is not None
        else ""
    )
    readme = f"""# PR Cell Trajectories

This directory contains agent trajectories represented as ordered PR-quadtree
leaf-cell sequences.

Files:
- `{trajectories_path.name}` has one row per trajectory segment.
- `{runs_path.name}` has one row per consecutive run in the same quadtree cell.
{sqlite_text}- `cell_vocabulary.csv` maps integer cell tokens back to quadtree leaf ids.
- `summary.json` records input/output counts and generation parameters.

The normalized run table is usually the most efficient representation for large
datasets. Expanding a sequence means repeating each `cell_token` in
`cell_runs` by its `observations`, ordered by `trajectory_id, run_index`.
"""
    (output_dir / "README.md").write_text(readme)


def main() -> None:
    args = parse_args()
    window_start = parse_optional_datetime(args.window_start)
    window_end = parse_optional_datetime(args.window_end)
    if window_start is not None and window_end is not None and window_end <= window_start:
        raise ValueError("--window-end must be later than --window-start")

    quadtree_dir = args.quadtree_dir.resolve()
    assignments_path = (
        args.assignments.resolve()
        if args.assignments
        else quadtree_dir / "pr_quadtree_assignments.csv.gz"
    )
    output_dir = (
        args.output_dir.resolve() if args.output_dir else quadtree_dir / "cell_trajectories"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if not assignments_path.exists():
        raise RuntimeError(f"Assignment file does not exist: {assignments_path}")

    suffix = ".csv.gz" if args.gzip else ".csv"
    trajectories_path = output_dir / f"trajectories{suffix}"
    runs_path = output_dir / f"trajectory_cell_runs{suffix}"
    sqlite_path = output_dir / "trajectories.sqlite" if args.sqlite else None
    if sqlite_path is not None and sqlite_path.exists():
        sqlite_path.unlink()
    sqlite_writer = SqliteWriter(sqlite_path, args.sqlite_batch_size) if sqlite_path else None

    vocab = CellVocabulary()
    states: dict[int, AgentState] = {}
    trajectory_id = 0
    assignment_rows = 0
    run_rows = 0
    trajectory_rows = 0
    skipped_rows = 0
    first_timestamp: datetime | None = None
    last_timestamp: datetime | None = None
    timestamps: set[datetime] = set()
    trajectory_observations: list[int] = []

    try:
        with open_output(trajectories_path, args.gzip) as trajectory_handle, open_output(
            runs_path, args.gzip
        ) as run_handle:
            trajectory_writer = csv.writer(trajectory_handle)
            run_writer = csv.writer(run_handle)
            trajectory_writer.writerow(
                [
                    "trajectory_id",
                    "agent_id",
                    "segment_index",
                    "segment_label",
                    "start_step",
                    "end_step",
                    "start_time",
                    "end_time",
                    "observations",
                    "transitions",
                    "unique_cells",
                    "rle_cell_tokens",
                    "plain_cell_tokens",
                ]
            )
            run_writer.writerow(
                [
                    "trajectory_id",
                    "agent_id",
                    "segment_index",
                    "segment_label",
                    "run_index",
                    "leaf_id",
                    "cell_token",
                    "start_step",
                    "end_step",
                    "start_time",
                    "end_time",
                    "observations",
                ]
            )

            for assignment in iter_assignments(
                assignments_path, args.max_rows, window_start, window_end
            ):
                assignment_rows += 1
                timestamps.add(assignment.timestamp)
                first_timestamp = (
                    assignment.timestamp
                    if first_timestamp is None
                    else min(first_timestamp, assignment.timestamp)
                )
                last_timestamp = (
                    assignment.timestamp
                    if last_timestamp is None
                    else max(last_timestamp, assignment.timestamp)
                )
                state = states.setdefault(assignment.agent_id, AgentState())

                if args.segment_mode == "home-to-home":
                    if should_split_home_to_home(assignment, state, args.home_mode):
                        trajectory_observations.append(state.builder.observations)
                        run_rows += finish_builder(
                            trajectory_writer,
                            run_writer,
                            sqlite_writer,
                            state.builder,
                            args.sequence_format,
                        )
                        trajectory_rows += 1
                        trajectory_id += 1
                        state.builder = start_builder(
                            assignment,
                            state,
                            trajectory_id,
                            vocab,
                            args.segment_mode,
                            args.sequence_format,
                        )
                    elif state.builder is None:
                        if should_start_home_to_home(assignment, state, args.home_mode):
                            trajectory_id += 1
                            state.builder = start_builder(
                                assignment,
                                state,
                                trajectory_id,
                                vocab,
                                args.segment_mode,
                                args.sequence_format,
                            )
                        else:
                            skipped_rows += 1
                    else:
                        token = vocab.token(assignment.leaf_id)
                        closed_run = state.builder.append(assignment, token)
                        if closed_run is not None:
                            write_run(run_writer, sqlite_writer, state.builder, closed_run)
                            run_rows += 1

                    state.previous_mode = assignment.current_mode
                    state.previous_timestamp = assignment.timestamp
                    continue

                if state.builder is not None and args.segment_mode == "daily" and should_split_daily(
                    assignment, state
                ):
                    trajectory_observations.append(state.builder.observations)
                    run_rows += finish_builder(
                        trajectory_writer,
                        run_writer,
                        sqlite_writer,
                        state.builder,
                        args.sequence_format,
                    )
                    trajectory_rows += 1
                    state.builder = None

                if state.builder is None:
                    trajectory_id += 1
                    state.builder = start_builder(
                        assignment,
                        state,
                        trajectory_id,
                        vocab,
                        args.segment_mode,
                        args.sequence_format,
                    )
                else:
                    token = vocab.token(assignment.leaf_id)
                    closed_run = state.builder.append(assignment, token)
                    if closed_run is not None:
                        write_run(run_writer, sqlite_writer, state.builder, closed_run)
                        run_rows += 1

                state.previous_mode = assignment.current_mode
                state.previous_timestamp = assignment.timestamp

            for state in states.values():
                if state.builder is None:
                    continue
                trajectory_observations.append(state.builder.observations)
                run_rows += finish_builder(
                    trajectory_writer,
                    run_writer,
                    sqlite_writer,
                    state.builder,
                    args.sequence_format,
                )
                trajectory_rows += 1
    finally:
        if sqlite_writer is not None:
            sqlite_writer.close()

    vocab.write(output_dir)

    source_summary_path = quadtree_dir / "summary.json"
    source_summary = {}
    if source_summary_path.exists():
        with source_summary_path.open() as handle:
            source_summary = json.load(handle)

    summary = {
        "input": {
            "assignments_file": str(assignments_path),
            "assignment_rows_processed": assignment_rows,
            "assignment_rows_skipped": skipped_rows,
            "first_timestamp": None if first_timestamp is None else first_timestamp.isoformat(),
            "last_timestamp": None if last_timestamp is None else last_timestamp.isoformat(),
            "timestamps": len(timestamps),
            "source_quadtree_summary": source_summary,
        },
        "output": {
            "output_dir": str(output_dir),
            "trajectories_file": trajectories_path.name,
            "cell_runs_file": runs_path.name,
            "sqlite_file": None if sqlite_path is None else sqlite_path.name,
            "cell_vocabulary_file": "cell_vocabulary.csv",
            "trajectories": trajectory_rows,
            "cell_runs": run_rows,
            "agents": len(states),
            "cells": len(vocab.tokens),
            "trajectory_observations_min": (
                min(trajectory_observations) if trajectory_observations else 0
            ),
            "trajectory_observations_max": (
                max(trajectory_observations) if trajectory_observations else 0
            ),
        },
        "parameters": {
            "segment_mode": args.segment_mode,
            "home_mode": args.home_mode,
            "sequence_format": args.sequence_format,
            "gzip_csv": args.gzip,
            "sqlite": args.sqlite,
            "max_rows": args.max_rows,
            "window_start": None if window_start is None else window_start.isoformat(),
            "window_end": None if window_end is None else window_end.isoformat(),
        },
    }
    with (output_dir / "summary.json").open("w") as handle:
        json.dump(summary, handle, indent=2, sort_keys=True)
    write_readme(output_dir, trajectories_path, runs_path, sqlite_path)

    print(f"Wrote {trajectory_rows} trajectories to {output_dir}")
    print(f"Cell runs: {run_rows}")
    print(f"Agents: {len(states)}")
    print(f"Cells: {len(vocab.tokens)}")


if __name__ == "__main__":
    main()
