"""Run the Task A preprocessing pilot on the complete Bearing1_1 trajectory."""

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from matplotlib.figure import Figure

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.xjtu_sy import (
    BASELINE, CONSECUTIVE, channel_rms, detect_fpt, fft_windows, read_signal, source_files,
)


def run(root: Path, output: Path) -> None:
    files = source_files(root, "Bearing1_1")

    all_rms = []
    for path in files:
        signal = read_signal(path)
        all_rms.append(channel_rms(signal))
        features = fft_windows(signal)
        if features.shape != (16, 2, 1024) or not np.isfinite(features).all():
            raise ValueError(f"Invalid FFT features in {path}")

    # Pilot choices fixed before inspecting the trajectory.
    baseline_files = BASELINE
    consecutive = CONSECUTIVE
    rms = np.stack(all_rms)
    fpt, threshold, _ = detect_fpt(rms)
    summary = {
        "bearing": "Bearing1_1", "split": "Task A source train",
        "files": len(files), "windows": len(files) * 16,
        "fft_batch_shape": list(features.shape), "baseline_files": baseline_files,
        "sigma_multiplier": 3, "consecutive_same_channel": consecutive,
        "threshold_horizontal_vertical": threshold.tolist(), "estimated_fpt_file": fpt,
        "healthy_files": fpt, "degradation_files": len(files) - fpt if fpt else None,
    }
    output.mkdir(parents=True, exist_ok=True)
    with (output / "rms.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["file_idx", "horizontal_rms", "vertical_rms"])
        writer.writerows((idx, *values) for idx, values in enumerate(rms, start=1))

    figure = Figure(figsize=(8, 4.4), layout="constrained")
    ax = figure.subplots()
    for channel, (label, color) in enumerate([("Horizontal", "#246387"), ("Vertical", "#ac502a")]):
        ax.plot(range(1, len(rms) + 1), rms[:, channel], label=label, color=color)
        ax.axhline(threshold[channel], color=color, linestyle=":", linewidth=1)
    ax.axvspan(1, baseline_files, color="grey", alpha=0.12, label="Baseline interval")
    if fpt is not None:
        ax.axvline(fpt, color="#4b443e", linestyle="--", label=f"Estimated FPT (file {fpt})")
    ax.set(title="Bearing1_1 | Task A source training bearing", xlabel="File index (one per minute)",
           ylabel="Vibration RMS (g, log scale)", yscale="log", xlim=(1, len(rms)))
    ax.legend(frameon=False)
    figure.savefig(output / "rms.png", dpi=180)
    report = json.dumps(summary, indent=2, allow_nan=False)
    (output / "summary.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/XJTU-SY"))
    parser.add_argument("--output", type=Path, default=Path("outputs/results/pilot_bearing1_1"))
    args = parser.parse_args()
    run(args.root, args.output)
