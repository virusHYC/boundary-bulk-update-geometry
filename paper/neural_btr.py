"""Trained-neural BTR measurement artifact.

This script trains two tiny NumPy neural samplers on the uniform palindrome law
over 12-bit strings and records birth, commitment, and revision indices from
their trajectories.  It is a reproducible toy measurement, not a benchmark for
large generative models.
"""

from __future__ import annotations

import csv
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SEED = 20260534
N_BITS = 12
HALF_BITS = N_BITS // 2
N_TRAJECTORIES = 512
MASK_SIZES = (1, 3, 6)
BULK_STEPS = 16
AR_HIDDEN = 40
DENOISER_HIDDEN = 48

OUT_DIR = Path(__file__).resolve().parent
SUMMARY_CSV = OUT_DIR / "neural_btr_summary.csv"
TRAJECTORY_CSV = OUT_DIR / "neural_btr_trajectories.csv"
TRAINING_CSV = OUT_DIR / "neural_btr_training.csv"


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def binary_cross_entropy(prob: np.ndarray, target: np.ndarray) -> float:
    eps = 1e-7
    prob = np.clip(prob, eps, 1.0 - eps)
    return float(-np.mean(target * np.log(prob) + (1.0 - target) * np.log(1.0 - prob)))


def palindrome_dataset(n_bits: int) -> np.ndarray:
    rows = []
    half = n_bits // 2
    for prefix in itertools.product((0, 1), repeat=half):
        row = tuple(prefix) + tuple(reversed(prefix))
        rows.append(row)
    return np.asarray(rows, dtype=np.float64)


def is_palindrome(bits: np.ndarray) -> bool:
    return bool(np.all(bits == bits[::-1]))


def pair_error(bits: np.ndarray) -> float:
    errors = 0
    for i in range(HALF_BITS):
        errors += int(bits[i] != bits[N_BITS - 1 - i])
    return errors / HALF_BITS


def ar_feature(prefix: np.ndarray, position: int) -> np.ndarray:
    values = np.zeros(N_BITS, dtype=np.float64)
    known = np.zeros(N_BITS, dtype=np.float64)
    if len(prefix):
        values[: len(prefix)] = 2.0 * prefix - 1.0
        known[: len(prefix)] = 1.0
    pos = np.zeros(N_BITS, dtype=np.float64)
    pos[position] = 1.0
    return np.concatenate([values, known, pos])


def denoiser_feature(state: np.ndarray, visible: np.ndarray) -> np.ndarray:
    values = np.zeros(N_BITS, dtype=np.float64)
    values[visible == 1.0] = 2.0 * state[visible == 1.0] - 1.0
    return np.concatenate([values, visible.astype(np.float64)])


@dataclass
class BinaryMLP:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    @classmethod
    def create(cls, rng: np.random.Generator, in_dim: int, hidden: int) -> "BinaryMLP":
        return cls(
            w1=rng.normal(0.0, 1.0 / np.sqrt(in_dim), size=(in_dim, hidden)),
            b1=np.zeros(hidden),
            w2=rng.normal(0.0, 1.0 / np.sqrt(hidden), size=(hidden, 1)),
            b2=np.zeros(1),
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ self.w1 + self.b1)
        return sigmoid(h @ self.w2 + self.b2)

    def train_epoch(
        self,
        x: np.ndarray,
        y: np.ndarray,
        rng: np.random.Generator,
        lr: float,
        batch_size: int,
    ) -> float:
        order = rng.permutation(len(x))
        losses = []
        for start in range(0, len(x), batch_size):
            idx = order[start : start + batch_size]
            xb = x[idx]
            yb = y[idx, None]
            h = np.tanh(xb @ self.w1 + self.b1)
            prob = sigmoid(h @ self.w2 + self.b2)
            losses.append(binary_cross_entropy(prob, yb))

            dlogit = (prob - yb) / len(xb)
            dw2 = h.T @ dlogit
            db2 = dlogit.sum(axis=0)
            dh = dlogit @ self.w2.T
            dz1 = dh * (1.0 - h * h)
            dw1 = xb.T @ dz1
            db1 = dz1.sum(axis=0)

            self.w2 -= lr * dw2
            self.b2 -= lr * db2
            self.w1 -= lr * dw1
            self.b1 -= lr * db1
        return float(np.mean(losses))


@dataclass
class MultiOutputMLP:
    w1: np.ndarray
    b1: np.ndarray
    w2: np.ndarray
    b2: np.ndarray

    @classmethod
    def create(
        cls, rng: np.random.Generator, in_dim: int, hidden: int, out_dim: int
    ) -> "MultiOutputMLP":
        return cls(
            w1=rng.normal(0.0, 1.0 / np.sqrt(in_dim), size=(in_dim, hidden)),
            b1=np.zeros(hidden),
            w2=rng.normal(0.0, 1.0 / np.sqrt(hidden), size=(hidden, out_dim)),
            b2=np.zeros(out_dim),
        )

    def predict(self, x: np.ndarray) -> np.ndarray:
        h = np.tanh(x @ self.w1 + self.b1)
        return sigmoid(h @ self.w2 + self.b2)

    def train_step(
        self,
        x: np.ndarray,
        y: np.ndarray,
        loss_mask: np.ndarray,
        lr: float,
    ) -> float:
        h = np.tanh(x @ self.w1 + self.b1)
        prob = sigmoid(h @ self.w2 + self.b2)
        eps = 1e-7
        clipped = np.clip(prob, eps, 1.0 - eps)
        denom = max(1.0, float(loss_mask.sum()))
        loss = -float(
            np.sum(
                loss_mask
                * (y * np.log(clipped) + (1.0 - y) * np.log(1.0 - clipped))
            )
            / denom
        )

        dlogit = (prob - y) * loss_mask / denom
        dw2 = h.T @ dlogit
        db2 = dlogit.sum(axis=0)
        dh = dlogit @ self.w2.T
        dz1 = dh * (1.0 - h * h)
        dw1 = x.T @ dz1
        db1 = dz1.sum(axis=0)

        self.w2 -= lr * dw2
        self.b2 -= lr * db2
        self.w1 -= lr * dw1
        self.b1 -= lr * db1
        return loss


def make_ar_training(data: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rows = []
    targets = []
    for sample in data:
        for pos in range(N_BITS):
            rows.append(ar_feature(sample[:pos], pos))
            targets.append(sample[pos])
    return np.vstack(rows), np.asarray(targets, dtype=np.float64)


def make_denoiser_batch(
    data: np.ndarray,
    rng: np.random.Generator,
    batch_size: int,
    mask_sizes: tuple[int, ...],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x_rows = []
    y_rows = []
    loss_masks = []
    for _ in range(batch_size):
        sample = data[int(rng.integers(0, len(data)))]
        mask_size = int(rng.choice(mask_sizes))
        masked = rng.choice(N_BITS, size=mask_size, replace=False)
        visible = np.ones(N_BITS, dtype=np.float64)
        visible[masked] = 0.0
        loss_mask = np.zeros(N_BITS, dtype=np.float64)
        loss_mask[masked] = 1.0
        x_rows.append(denoiser_feature(sample, visible))
        y_rows.append(sample)
        loss_masks.append(loss_mask)
    return np.vstack(x_rows), np.vstack(y_rows), np.vstack(loss_masks)


def train_models(data: np.ndarray, rng: np.random.Generator) -> tuple[BinaryMLP, MultiOutputMLP, list[dict[str, float]]]:
    ar_x, ar_y = make_ar_training(data)
    ar_model = BinaryMLP.create(rng, ar_x.shape[1], AR_HIDDEN)
    denoiser = MultiOutputMLP.create(rng, 2 * N_BITS, DENOISER_HIDDEN, N_BITS)
    log_rows: list[dict[str, float]] = []

    for epoch in range(1, 1601):
        loss = ar_model.train_epoch(ar_x, ar_y, rng, lr=0.035, batch_size=96)
        if epoch in {1, 50, 100, 200, 400, 800, 1200, 1600}:
            full_loss = binary_cross_entropy(ar_model.predict(ar_x), ar_y[:, None])
            log_rows.append({"model": "ar_mlp", "step": epoch, "loss": full_loss})

    denoise_loss = 0.0
    for step in range(1, 2601):
        xb, yb, mask = make_denoiser_batch(data, rng, batch_size=128, mask_sizes=MASK_SIZES)
        denoise_loss = denoiser.train_step(xb, yb, mask, lr=0.045)
        if step in {1, 50, 100, 250, 500, 1000, 1800, 2600}:
            log_rows.append({"model": "masked_denoiser_mlp", "step": step, "loss": denoise_loss})

    return ar_model, denoiser, log_rows


def sample_ar(
    model: BinaryMLP, rng: np.random.Generator
) -> tuple[np.ndarray, list[dict[str, float]]]:
    state = []
    records: list[dict[str, float]] = []
    for pos in range(N_BITS):
        prefix = np.asarray(state, dtype=np.float64)
        prob = float(model.predict(ar_feature(prefix, pos)[None, :])[0, 0])
        state.append(float(rng.random() < prob))
        old_size = pos
        records.append(
            {
                "step": pos + 1,
                "beta": 1.0 / max(1, old_size),
                "chi": 1.0,
                "rho": 0.0,
                "changed_fraction": 0.0,
            }
        )
    return np.asarray(state, dtype=np.float64), records


def sample_masked_bulk(
    model: MultiOutputMLP,
    mask_size: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, float]]]:
    state = rng.integers(0, 2, size=N_BITS).astype(np.float64)
    initial = state.copy()
    records: list[dict[str, float]] = []
    for step in range(1, BULK_STEPS + 1):
        masked = rng.choice(N_BITS, size=mask_size, replace=False)
        visible = np.ones(N_BITS, dtype=np.float64)
        visible[masked] = 0.0
        prob = model.predict(denoiser_feature(state, visible)[None, :])[0]
        old = state.copy()
        draws = rng.random(mask_size)
        state[masked] = (draws < prob[masked]).astype(np.float64)
        records.append(
            {
                "step": step,
                "beta": 0.0,
                "chi": 0.0,
                "rho": mask_size / N_BITS,
                "changed_fraction": float(np.mean(old != state)),
            }
        )
    return initial, state, records


def summarize_records(records: list[dict[str, float]]) -> dict[str, float]:
    return {
        "mean_beta": float(np.mean([row["beta"] for row in records])),
        "mean_chi": float(np.mean([row["chi"] for row in records])),
        "mean_rho": float(np.mean([row["rho"] for row in records])),
        "mean_changed_fraction": float(np.mean([row["changed_fraction"] for row in records])),
    }


def repair_fraction(initial_error: float, final_error: float) -> float:
    if initial_error == 0.0:
        return 1.0 if final_error == 0.0 else 0.0
    return max(0.0, (initial_error - final_error) / initial_error)


def main() -> None:
    rng = np.random.default_rng(SEED)
    data = palindrome_dataset(N_BITS)
    ar_model, denoiser, training_rows = train_models(data, rng)

    summary_rows: list[dict[str, object]] = []
    trajectory_rows: list[dict[str, object]] = []

    ar_records: list[dict[str, float]] = []
    ar_valid = []
    ar_pair_errors = []
    for traj in range(N_TRAJECTORIES):
        final, records = sample_ar(ar_model, rng)
        ar_records.extend(records)
        ar_valid.append(float(is_palindrome(final)))
        ar_pair_errors.append(pair_error(final))
        for row in records:
            trajectory_rows.append(
                {
                    "sampler": "ar_neural_palindrome",
                    "trajectory": traj,
                    "step": row["step"],
                    "beta": row["beta"],
                    "chi": row["chi"],
                    "rho": row["rho"],
                    "changed_fraction": row["changed_fraction"],
                    "initial_pair_error": "",
                    "final_pair_error": pair_error(final),
                    "final_valid": int(is_palindrome(final)),
                }
            )

    summary_rows.append(
        {
            "sampler": "ar_neural_palindrome",
            "n_bits": N_BITS,
            "train_examples": len(data),
            "trajectories": N_TRAJECTORIES,
            "mask_size": 0,
            "steps": N_BITS,
            **summarize_records(ar_records),
            "initial_pair_error": "",
            "final_pair_error": float(np.mean(ar_pair_errors)),
            "pair_repair_fraction": "",
            "final_valid_rate": float(np.mean(ar_valid)),
        }
    )

    for mask_size in MASK_SIZES:
        records_for_sampler: list[dict[str, float]] = []
        initial_errors = []
        final_errors = []
        repairs = []
        valid = []
        for traj in range(N_TRAJECTORIES):
            initial, final, records = sample_masked_bulk(denoiser, mask_size, rng)
            initial_error = pair_error(initial)
            final_error = pair_error(final)
            records_for_sampler.extend(records)
            initial_errors.append(initial_error)
            final_errors.append(final_error)
            repairs.append(repair_fraction(initial_error, final_error))
            valid.append(float(is_palindrome(final)))
            for row in records:
                trajectory_rows.append(
                    {
                        "sampler": f"masked_neural_palindrome_k{mask_size}",
                        "trajectory": traj,
                        "step": row["step"],
                        "beta": row["beta"],
                        "chi": row["chi"],
                        "rho": row["rho"],
                        "changed_fraction": row["changed_fraction"],
                        "initial_pair_error": initial_error,
                        "final_pair_error": final_error,
                        "final_valid": int(is_palindrome(final)),
                    }
                )

        summary_rows.append(
            {
                "sampler": f"masked_neural_palindrome_k{mask_size}",
                "n_bits": N_BITS,
                "train_examples": len(data),
                "trajectories": N_TRAJECTORIES,
                "mask_size": mask_size,
                "steps": BULK_STEPS,
                **summarize_records(records_for_sampler),
                "initial_pair_error": float(np.mean(initial_errors)),
                "final_pair_error": float(np.mean(final_errors)),
                "pair_repair_fraction": float(np.mean(repairs)),
                "final_valid_rate": float(np.mean(valid)),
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
            "initial_pair_error",
            "final_pair_error",
            "final_valid",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(trajectory_rows)

    with TRAINING_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "step", "loss"])
        writer.writeheader()
        writer.writerows(training_rows)

    print(f"wrote {SUMMARY_CSV}")
    print(f"wrote {TRAJECTORY_CSV}")
    print(f"wrote {TRAINING_CSV}")
    for row in summary_rows:
        print(row)


if __name__ == "__main__":
    main()
