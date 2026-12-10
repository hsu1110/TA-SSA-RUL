"""Run the Task A preprocessing pilot on the complete Bearing1_1 trajectory."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure


def run(root: Path, output: Path) -> None:
    folder = root / "35Hz12kN" / "Bearing1_1"
    files = sorted(folder.glob("*.csv"), key=lambda path: int(path.stem))
    if [p.stem for p in files] != [str(i) for i in range(1, 124)]:
        raise ValueError(f"Expected 1.csv through 123.csv in {folder}")

    all_rms = []
    for path in files:
        with path.open(encoding="utf-8-sig") as source:
            columns = next(csv.reader([source.readline()]))
            if columns != ["Horizontal_vibration_signals", "Vertical_vibration_signals"]:
                raise ValueError(f"Unexpected channel order in {path}")
            signal = np.loadtxt(source, delimiter=",", ndmin=2)
        if signal.shape != (32768, 2) or not np.isfinite(signal).all():
            raise ValueError(f"Invalid signal in {path}")
        all_rms.append(np.sqrt(np.mean(signal**2, axis=0)))
        windows = signal.T.reshape(2, 16, 2048).transpose(1, 0, 2)
        features = np.log1p(np.abs(np.fft.rfft(windows, axis=-1)[..., 1:]))
        if features.shape != (16, 2, 1024) or not np.isfinite(features).all():
            raise ValueError(f"Invalid FFT features in {path}")

    # Pilot choices fixed before inspecting the trajectory.
    baseline_files = 20
    consecutive = 5
    rms = np.stack(all_rms)
    initial = rms[:baseline_files]
    threshold = initial.mean(axis=0) + 3 * initial.std(axis=0, ddof=0)
    above = rms > threshold
    fpt = next(
        (start + 1 for start in range(baseline_files, len(rms) - consecutive + 1)
         if above[start:start + consecutive].all(axis=0).any()),
        None,
    )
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
