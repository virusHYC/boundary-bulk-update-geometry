"""Exact-table BTR measurement artifact.

This script trains tiny empirical conditional-table samplers on the uniform
even-parity distribution and records birth, commitment, and revision indices
from their sampling trajectories.  It is a diagnostic harness, not a neural
benchmark.
"""

from __future__ import annotations

import csv
import itertools
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean


SEED = 20260524
N_BITS = 12
N_TRAJECTORIES = 512
MASK_SIZES = (1, 3, 6, 12)

OUT_DIR = Path(__file__).resolve().parent
SUMMARY_CSV = OUT_DIR / "table_btr_summary.csv"
TRAJECTORY_CSV = OUT_DIR / "table_btr_trajectories.csv"


def even_parity(bits: tuple[int, ...]) -> bool:
    return sum(bits) % 2 == 0


def bitstrings(n_bits: int) -> list[tuple[int, ...]]:
    return list(itertools.product((0, 1), repeat=n_bits))


def train_even_parity_dataset(n_bits: int) -> list[tuple[int, ...]]:
    return [bits for bits in bitstrings(n_bits) if even_parity(bits)]


def train_ar_tables(samples: list[tuple[int, ...]]) -> list[dict[tuple[int, ...], float]]:
    counts: list[dict[tuple[int, ...], list[int]]] = [defaultdict(lambda: [0, 0]) for _ in samples[0]]
    for row in samples:
        for i, value in enumerate(row):
            prefix = row[:i]
            counts[i][prefix][value] += 1

    tables: list[dict[tuple[int, ...], float]] = []
    for i, table_counts in enumerate(counts):
        table: dict[tuple[int, ...], float] = {}
        for prefix, count_pair in table_counts.items():
            total = count_pair[0] + count_pair[1]
            table[prefix] = count_pair[1] / total
        tables.append(table)
    return tables


def sample_ar(
    tables: list[dict[tuple[int, ...], float]], rng: random.Random
) -> tuple[tuple[int, ...], list[dict[str, float]]]:
    state: list[int] = []
    records: list[dict[str, float]] = []
    for i, table in enumerate(tables):
        old_size = len(state)
        p_one = table[tuple(state)]
        state.append(1 if rng.random() < p_one else 0)
        records.append(
            {
                "step": i + 1,
                "beta": 1.0 / max(1, old_size),
                "chi": 1.0,
                "rho": 0.0,
                "changed_fraction": 0.0,
            }
        )
    return tuple(state), records


def conditional_candidates(
    samples: list[tuple[int, ...]],
    visible: dict[int, int],
) -> list[tuple[int, ...]]:
    candidates = []
    for row in samples:
        if all(row[i] == value for i, value in visible.items()):
            candidates.append(row)
    if not candidates:
        raise RuntimeError("empty empirical conditional table")
    return candidates


def sample_masked_bulk(
    samples: list[tuple[int, ...]],
    mask_size: int,
    rng: random.Random,
) -> tuple[tuple[int, ...], list[dict[str, float]], tuple[int, ...]]:
    initial = tuple(1 if rng.random() < 0.5 else 0 for _ in range(len(samples[0])))
    mask = tuple(sorted(rng.sample(range(len(initial)), mask_size)))
    visible = {i: value for i, value in enumerate(initial) if i not in mask}
    candidate = rng.choice(conditional_candidates(samples, visible))
    state = list(initial)
    changes = 0
    for i in mask:
        if state[i] != candidate[i]:
            changes += 1
        state[i] = candidate[i]
    records = [
        {
            "step": 1,
            "beta": 0.0,
            "chi": 0.0,
            "rho": mask_size / len(initial),
            "changed_fraction": changes / len(initial),
        }
    ]
    return tuple(state), records, initial


def summarize(records: list[dict[str, float]]) -> dict[str, float]:
    return {
        "mean_beta": mean(row["beta"] for row in records),
        "mean_chi": mean(row["chi"] for row in records),
        "mean_rho": mean(row["rho"] for row in records),
        "mean_changed_fraction": mean(row["changed_fraction"] for row in records),
    }


def main() -> None:
    rng = random.Random(SEED)
    samples = train_even_parity_dataset(N_BITS)
    ar_tables = train_ar_tables(samples)
    summary_rows: list[dict[str, object]] = []
    trajectory_rows: list[dict[str, object]] = []

    ar_valid = 0
    ar_step_records: list[dict[str, float]] = []
    for traj in range(N_TRAJECTORIES):
        final, records = sample_ar(ar_tables, rng)
        ar_valid += int(even_parity(final))
        ar_step_records.extend(records)
        for row in records:
            trajectory_rows.append(
                {
                    "sampler": "ar_empirical_conditionals",
                    "trajectory": traj,
                    "step": row["step"],
                    "beta": row["beta"],
                    "chi": row["chi"],
                    "rho": row["rho"],
                    "changed_fraction": row["changed_fraction"],
                    "final_even": int(even_parity(final)),
                }
            )

    ar_summary = summarize(ar_step_records)
    summary_rows.append(
        {
            "sampler": "ar_empirical_conditionals",
            "n_bits": N_BITS,
            "train_examples": len(samples),
            "trajectories": N_TRAJECTORIES,
            "mask_size": 0,
            **ar_summary,
            "final_even_rate": ar_valid / N_TRAJECTORIES,
        }
    )

    for mask_size in MASK_SIZES:
        valid = 0
        step_records: list[dict[str, float]] = []
        for traj in range(N_TRAJECTORIES):
            final, records, initial = sample_masked_bulk(samples, mask_size, rng)
            valid += int(even_parity(final))
            step_records.extend(records)
            for row in records:
                trajectory_rows.append(
                    {
                        "sampler": f"masked_bulk_empirical_k{mask_size}",
                        "trajectory": traj,
                        "step": row["step"],
                        "beta": row["beta"],
                        "chi": row["chi"],
                        "rho": row["rho"],
                        "changed_fraction": row["changed_fraction"],
                        "initial_even": int(even_parity(initial)),
                        "final_even": int(even_parity(final)),
                    }
                )
        bulk_summary = summarize(step_records)
        summary_rows.append(
            {
                "sampler": f"masked_bulk_empirical_k{mask_size}",
                "n_bits": N_BITS,
                "train_examples": len(samples),
                "trajectories": N_TRAJECTORIES,
                "mask_size": mask_size,
                **bulk_summary,
                "final_even_rate": valid / N_TRAJECTORIES,
            }
        )

    with SUMMARY_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    with TRAJECTORY_CSV.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "sampler",
            "trajectory",
            "step",
            "beta",
            "chi",
            "rho",
            "changed_fraction",
            "initial_even",
            "final_even",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trajectory_rows)

    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {TRAJECTORY_CSV}")
    for row in summary_rows:
        print(row)


if __name__ == "__main__":
    main()
