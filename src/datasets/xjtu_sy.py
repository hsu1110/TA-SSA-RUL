import csv
from pathlib import Path

import numpy as np


SOURCE_CONDITIONS = {"1": "35Hz12kN", "2": "37.5Hz11kN"}
# File counts for complete XJTU-SY run-to-failure source trajectories.
SOURCE_LENGTHS = {
    "Bearing1_1": 123, "Bearing1_2": 161, "Bearing1_3": 158,
    "Bearing1_4": 122, "Bearing1_5": 52, "Bearing2_1": 491,
    "Bearing2_2": 161, "Bearing2_3": 533, "Bearing2_4": 42, "Bearing2_5": 339,
}
TRAIN = tuple(name for name in SOURCE_LENGTHS if not name.endswith("_5"))
VALIDATION = ("Bearing1_5", "Bearing2_5")
BASELINE = 20
CONSECUTIVE = 5


def source_files(root: Path, bearing: str) -> list[Path]:
    condition = SOURCE_CONDITIONS[bearing.removeprefix("Bearing").split("_")[0]]
    folder = root / condition / bearing
    files = sorted(folder.glob("*.csv"), key=lambda p: int(p.stem))
    if [p.stem for p in files] != [str(i) for i in range(1, SOURCE_LENGTHS[bearing] + 1)]:
        raise ValueError(f"Incomplete trajectory in {folder}")
    return files


def read_signal(path: Path) -> np.ndarray:
    with path.open(encoding="utf-8-sig") as handle:
        if next(csv.reader([handle.readline()])) != ["Horizontal_vibration_signals", "Vertical_vibration_signals"]:
            raise ValueError(f"Invalid channel header in {path}")
        signal = np.loadtxt(handle, delimiter=",", ndmin=2)
    if signal.shape != (32768, 2) or not np.isfinite(signal).all():
        raise ValueError(f"Invalid signal in {path}")
    return signal


def channel_rms(signal: np.ndarray) -> np.ndarray:
    return np.sqrt(np.mean(signal**2, axis=0))


def fft_windows(signal: np.ndarray) -> np.ndarray:
    windows = signal.T.reshape(2, 16, 2048).transpose(1, 0, 2)
    return np.log1p(np.abs(np.fft.rfft(windows, axis=-1)[..., 1:]))


def detect_fpt(rms: np.ndarray):
    initial = rms[:BASELINE]
    threshold = initial.mean(axis=0) + 3 * initial.std(axis=0, ddof=0)
    above = rms > threshold
    for start in range(BASELINE, len(rms) - CONSECUTIVE + 1):
        channels = above[start:start + CONSECUTIVE].all(axis=0)
        if channels.any():
            return start + 1, threshold, channels
    return None, threshold, np.zeros(2, dtype=bool)
