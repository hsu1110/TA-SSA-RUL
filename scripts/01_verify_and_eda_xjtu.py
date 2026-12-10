"""Audit the fixed pilot FPT rule on Task A source bearings only."""

import argparse
import csv
from itertools import groupby
from pathlib import Path
import sys

import numpy as np
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.xjtu_sy import (
    BASELINE, CONSECUTIVE, TRAIN, VALIDATION, channel_rms, detect_fpt, read_signal, source_files,
)


def longest_run(mask):
    return max((sum(1 for _ in group) for value, group in groupby(mask) if value), default=0)


def audit(root, output):
    results = []
    rms_rows = []
    figure = Figure(figsize=(13, 14), layout="constrained")
    axes = figure.subplots(5, 2).flatten()
    ordered = TRAIN + VALIDATION
    for ax, name in zip(axes, ordered):
        files = source_files(root, name)
        rms = np.stack([channel_rms(read_signal(p)) for p in files])
        fpt, threshold, channels = detect_fpt(rms)
        above = rms > threshold
        role = "train" if name in TRAIN else "validation"
        post = above[fpt + CONSECUTIVE - 1:] if fpt is not None else None
        row = dict(
            bearing=name, split=role, files=len(files), fpt=fpt,
            confirmed=fpt + CONSECUTIVE - 1 if fpt else None,
            channel="+".join(c for c, hit in zip(("H", "V"), channels) if hit),
            healthy_files=fpt, degradation_files=len(files) - fpt if fpt else None,
            threshold_h=threshold[0], threshold_v=threshold[1],
            longest_above_h=longest_run(above[BASELINE:, 0]),
            longest_above_v=longest_run(above[BASELINE:, 1]),
            longest_return_both_below=longest_run(~post.any(axis=1)) if post is not None else None,
        )
        results.append(row)
        print(name, row, flush=True)
        rms_rows.extend((name, i, *values) for i, values in enumerate(rms, start=1))
        for ch, (label, color) in enumerate([("Horizontal", "#147796"), ("Vertical", "#b75731")]):
            ax.plot(range(1, len(files) + 1), rms[:, ch], color=color, linewidth=1.2, label=label)
            ax.axhline(threshold[ch], color=color, linestyle=":", linewidth=1)
        ax.axvspan(1, BASELINE, color="#cdd7dd", alpha=0.4)
        if fpt is not None:
            ax.axvline(fpt, color="#323232", linestyle="--", linewidth=1)
        ax.set(title=f"{name} ({role})   |   FPT {fpt if fpt else 'unresolved'}",
               yscale="log", ylabel="RMS (g)", xlabel="File index", xlim=(1, len(files)))
    axes[0].legend(frameon=False)
    figure.suptitle("Task A source bearings   |   fixed RMS thresholds and offline FPT")
    output.mkdir(parents=True, exist_ok=True)
    figure.savefig(output / "source_fpt.png", dpi=160)
    with (output / "source_fpt.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    with (output / "source_rms.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(("bearing", "file_idx", "horizontal_rms", "vertical_rms"))
        writer.writerows(rms_rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/XJTU-SY"))
    parser.add_argument("--output", type=Path, default=Path("outputs/results/task_a"))
    args = parser.parse_args()
    audit(args.root, args.output)
