"""Extract separate source statistics for the three selected Task A checkpoints."""

from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.datasets.xjtu_sy import TRAIN, fft_windows, read_signal, source_files
from src.methods.source_stats import (
    RESULTS, VALIDATION_RESULTS, selected_checkpoint, selections, source_statistics, stats_path,
)


@torch.inference_mode()
def extract():
    audit = pd.read_csv(RESULTS / "source_fpt.csv").set_index("bearing").loc[list(TRAIN)]
    models = [(row, *selected_checkpoint(row)) for row in selections()]
    collected = {row.seed: [] for row, *_ in models}
    for bearing, record in audit.iterrows():
        files = source_files(Path("data/raw/XJTU-SY"), bearing)
        if record.split != "train" or len(files) != record.files or not 1 <= record.fpt < len(files):
            raise ValueError(f"Invalid training audit for {bearing}")
        signals = torch.from_numpy(np.concatenate([fft_windows(read_signal(p)).astype("float32") for p in files]))
        for row, model, mean, std in models:
            features = [model.extract_features((batch - mean) / (std + 1e-6)) for batch in signals.split(64)]
            collected[row.seed].append(torch.cat(features))
    summaries = []
    for row, model, _, _ in models:
        stats = source_statistics(collected.pop(row.seed), (audit.fpt * 16).tolist(), model.head)
        stats.update(seed=row.seed, epoch=row.epoch, checkpoint_sha256=row.sha256)
        path = stats_path(row.seed)
        temp = path.with_suffix(".tmp")
        torch.save(stats, temp)
        if temp.stat().st_size >= 1_000_000:
            raise ValueError("Source summary exceeds size budget")
        temp.replace(path)
        summaries.append(dict(seed=row.seed, epoch=row.epoch, k=stats["K"], explained=stats["explained_var_ratio"],
                              min_var_all=stats["var_all"].min().item(), min_var_healthy=stats["var_H"].min().item(),
                              train_windows=sum(stats["windows"]), healthy_windows=sum(stats["healthy_windows"]),
                              bytes=path.stat().st_size, checkpoint_sha256=row.sha256))
    VALIDATION_RESULTS.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(VALIDATION_RESULTS / "source_stats.csv", index=False)
    print(pd.DataFrame(summaries).to_string(index=False))


if __name__ == "__main__":
    torch.set_num_threads(6)
    extract()
