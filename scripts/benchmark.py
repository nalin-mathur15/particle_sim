#!/usr/bin/env python3
"""Benchmark fixed and adaptive particle schedulers and compute X.

X is defined by:
    X = 100 * (best_fixed_median - best_adaptive_median) / best_fixed_median

The cost metric is median nanoseconds per committed particle collision.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


def csv_list(text: str, cast):
    return [cast(item.strip()) for item in text.split(",") if item.strip()]


def run_once(binary: Path, args: list[str]) -> dict[str, Any]:
    command = [str(binary), *args, "--csv"]
    completed = subprocess.run(
        command,
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    lines = [line for line in completed.stdout.splitlines() if line.strip()]
    if len(lines) < 2:
        raise RuntimeError(
            f"Unexpected simulator output for {' '.join(command)}:\n{completed.stdout}\n{completed.stderr}"
        )
    row = next(csv.DictReader(lines[-2:]))

    integer_fields = {
        "n",
        "target_events",
        "physical_events",
        "particle_collisions",
        "wall_collisions",
        "windows",
        "heap_arity",
        "runtime_ns",
        "candidate_pairs",
        "exact_pair_tests",
        "pushed_events",
        "popped_events",
        "stale_events",
        "speed_guard_rebuilds",
        "grid_build_ns",
        "candidate_build_ns",
        "checksum",
    }
    float_fields = set(row) - integer_fields - {"scheduler", "workload"}
    for field in integer_fields:
        row[field] = int(row[field])
    for field in float_fields:
        row[field] = float(row[field])
    return row


def median(values: Iterable[float]) -> float:
    data = list(values)
    if not data:
        return float("nan")
    return float(statistics.median(data))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def format_table(rows: list[dict[str, Any]]) -> str:
    headers = [
        "workload",
        "n",
        "fixed ns/collision",
        "adaptive ns/collision",
        "X (%)",
        "best fixed H",
        "fixed heap",
        "adaptive heap",
    ]
    table_rows = [headers]
    for row in rows:
        table_rows.append(
            [
                str(row["workload"]),
                str(row["n"]),
                f"{row['best_fixed_median_ns_per_collision']:.1f}",
                f"{row['best_adaptive_median_ns_per_collision']:.1f}",
                f"{row['reduction_percent']:.2f}",
                f"{row['best_fixed_horizon']:.6g}",
                str(row["best_fixed_heap_arity"]),
                str(row["best_adaptive_heap_arity"]),
            ]
        )
    widths = [max(len(r[col]) for r in table_rows) for col in range(len(headers))]
    lines = []
    for index, row in enumerate(table_rows):
        lines.append(" | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))
        if index == 0:
            lines.append("-+-".join("-" * width for width in widths))
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("benchmark_results"))
    parser.add_argument("--n", default="256,1024")
    parser.add_argument("--workloads", default="uniform,clustered,two-temperature,jet")
    parser.add_argument("--horizons", default="0.0005,0.001,0.002,0.004,0.008")
    parser.add_argument("--heap-arities", default="2,4,8")
    parser.add_argument("--cell-factors", default="0.75,1.0,1.5")
    parser.add_argument("--events", type=int, default=20000)
    parser.add_argument("--phi", type=float, default=0.08)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--base-seed", type=int, default=1000)
    parser.add_argument("--skip-warmup", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--adaptive-levels", type=int, default=8)
    parser.add_argument("--adaptive-explore-period", type=int, default=8)
    args = parser.parse_args()

    binary = args.binary.resolve()
    if not binary.exists():
        parser.error(f"binary does not exist: {binary}")

    particle_counts = csv_list(args.n, int)
    workloads = csv_list(args.workloads, str)
    horizons = csv_list(args.horizons, float)
    heap_arities = csv_list(args.heap_arities, int)
    cell_factors = csv_list(args.cell_factors, float)

    if args.validate:
        validate_command = [
            str(binary),
            "--validate",
            "--n",
            "24",
            "--events",
            "250",
            "--phi",
            "0.05",
            "--horizon",
            str(min(horizons)),
            "--workload",
            "uniform",
        ]
        subprocess.run(validate_command, check=True)

    raw_rows: list[dict[str, Any]] = []
    total_configurations = (
        len(particle_counts)
        * len(workloads)
        * len(heap_arities)
        * len(cell_factors)
        * (len(horizons) + 1)
    )
    completed_configurations = 0

    for n, workload, heap_arity, cell_factor in itertools.product(
        particle_counts, workloads, heap_arities, cell_factors
    ):
        common = [
            "--workload",
            workload,
            "--n",
            str(n),
            "--events",
            str(args.events),
            "--phi",
            str(args.phi),
            "--heap-arity",
            str(heap_arity),
            "--cell-factor",
            str(cell_factor),
        ]

        for horizon in horizons:
            config_args = [
                "--scheduler",
                "fixed",
                *common,
                "--horizon",
                str(horizon),
            ]
            if not args.skip_warmup:
                run_once(binary, [*config_args, "--seed", str(args.base_seed)])
            for repeat in range(args.repeats):
                seed = args.base_seed + repeat
                row = run_once(binary, [*config_args, "--seed", str(seed)])
                row.update(
                    {
                        "repeat": repeat,
                        "requested_horizon": horizon,
                        "adaptive_min_horizon": "",
                        "adaptive_max_horizon": "",
                    }
                )
                raw_rows.append(row)
            completed_configurations += 1
            print(
                f"[{completed_configurations}/{total_configurations}] fixed "
                f"workload={workload} n={n} H={horizon:g} heap={heap_arity} cell={cell_factor:g}",
                file=sys.stderr,
            )

        adaptive_args = [
            "--scheduler",
            "adaptive",
            *common,
            "--adaptive-min-horizon",
            str(min(horizons)),
            "--adaptive-max-horizon",
            str(max(horizons)),
            "--adaptive-levels",
            str(args.adaptive_levels),
            "--adaptive-explore-period",
            str(args.adaptive_explore_period),
        ]
        if not args.skip_warmup:
            run_once(binary, [*adaptive_args, "--seed", str(args.base_seed)])
        for repeat in range(args.repeats):
            seed = args.base_seed + repeat
            row = run_once(binary, [*adaptive_args, "--seed", str(seed)])
            row.update(
                {
                    "repeat": repeat,
                    "requested_horizon": "adaptive",
                    "adaptive_min_horizon": min(horizons),
                    "adaptive_max_horizon": max(horizons),
                }
            )
            raw_rows.append(row)
        completed_configurations += 1
        print(
            f"[{completed_configurations}/{total_configurations}] adaptive "
            f"workload={workload} n={n} heap={heap_arity} cell={cell_factor:g}",
            file=sys.stderr,
        )

    raw_path = args.output_dir / "raw_runs.csv"
    write_csv(raw_path, raw_rows)

    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in raw_rows:
        if row["scheduler"] == "fixed":
            key = (
                "fixed",
                row["workload"],
                row["n"],
                row["requested_horizon"],
                row["heap_arity"],
                row["cell_factor"],
            )
        else:
            key = (
                "adaptive",
                row["workload"],
                row["n"],
                row["heap_arity"],
                row["cell_factor"],
            )
        grouped[key].append(row)

    configuration_rows: list[dict[str, Any]] = []
    for key, rows in grouped.items():
        scheduler = key[0]
        if scheduler == "fixed":
            _, workload, n, horizon, heap_arity, cell_factor = key
        else:
            _, workload, n, heap_arity, cell_factor = key
            horizon = "adaptive"
        configuration_rows.append(
            {
                "scheduler": scheduler,
                "workload": workload,
                "n": n,
                "horizon": horizon,
                "heap_arity": heap_arity,
                "cell_factor": cell_factor,
                "median_ns_per_collision": median(r["ns_per_collision"] for r in rows),
                "median_ns_per_event": median(r["ns_per_event"] for r in rows),
                "median_pair_tests_per_collision": median(
                    r["pair_tests_per_collision"] for r in rows
                ),
                "median_stale_ratio": median(r["stale_ratio"] for r in rows),
                "median_windows": median(float(r["windows"]) for r in rows),
                "median_mean_horizon": median(r["horizon_mean"] for r in rows),
                "repeats": len(rows),
            }
        )

    write_csv(args.output_dir / "configuration_medians.csv", configuration_rows)

    summary_rows: list[dict[str, Any]] = []
    for workload, n in itertools.product(workloads, particle_counts):
        fixed = [
            row
            for row in configuration_rows
            if row["scheduler"] == "fixed"
            and row["workload"] == workload
            and row["n"] == n
        ]
        adaptive = [
            row
            for row in configuration_rows
            if row["scheduler"] == "adaptive"
            and row["workload"] == workload
            and row["n"] == n
        ]
        if not fixed or not adaptive:
            continue
        best_fixed = min(fixed, key=lambda row: row["median_ns_per_collision"])
        best_adaptive = min(adaptive, key=lambda row: row["median_ns_per_collision"])
        fixed_cost = best_fixed["median_ns_per_collision"]
        adaptive_cost = best_adaptive["median_ns_per_collision"]
        reduction = 100.0 * (fixed_cost - adaptive_cost) / fixed_cost
        summary_rows.append(
            {
                "workload": workload,
                "n": n,
                "best_fixed_median_ns_per_collision": fixed_cost,
                "best_fixed_horizon": best_fixed["horizon"],
                "best_fixed_heap_arity": best_fixed["heap_arity"],
                "best_fixed_cell_factor": best_fixed["cell_factor"],
                "best_adaptive_median_ns_per_collision": adaptive_cost,
                "best_adaptive_heap_arity": best_adaptive["heap_arity"],
                "best_adaptive_cell_factor": best_adaptive["cell_factor"],
                "best_adaptive_mean_horizon": best_adaptive["median_mean_horizon"],
                "reduction_percent": reduction,
                "fixed_median_pair_tests_per_collision": best_fixed[
                    "median_pair_tests_per_collision"
                ],
                "adaptive_median_pair_tests_per_collision": best_adaptive[
                    "median_pair_tests_per_collision"
                ],
                "fixed_median_stale_ratio": best_fixed["median_stale_ratio"],
                "adaptive_median_stale_ratio": best_adaptive["median_stale_ratio"],
            }
        )

    write_csv(args.output_dir / "summary.csv", summary_rows)
    print()
    print(format_table(summary_rows))
    print()
    print(f"Raw runs: {raw_path}")
    print(f"Configuration medians: {args.output_dir / 'configuration_medians.csv'}")
    print(f"Final X values: {args.output_dir / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
