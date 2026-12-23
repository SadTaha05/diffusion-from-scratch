"""Train every model used in the experiments: 2 noise schedules x 2 seeds.

Each model uses one CPU core, so four can train at the same time. Checkpoints are saved
at several moments, for the trained weights and for their moving average.
"""
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import torch

from ddpm import data
from ddpm.train import train

CHECKPOINTS = (1000, 2000, 4000, 8000)


def run(job):
    schedule, seed, steps, folder = job
    torch.set_num_threads(1)

    def save(step, model, average):
        name = f"{schedule}_s{seed}_{step}"
        torch.save({"model": model.state_dict(), "average": average.state_dict()}, folder / f"{name}.pt")
    checkpoints = [c * steps // CHECKPOINTS[-1] for c in CHECKPOINTS]
    _, _, history = train(schedule, seed, steps, checkpoints=checkpoints, on_checkpoint=save,
                          log=lambda m: print(m, flush=True))
    return {"schedule": schedule, "seed": seed, "history": history}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=CHECKPOINTS[-1])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--folder", default="checkpoints")
    args = p.parse_args()
    data.download()
    folder = Path(args.folder)
    folder.mkdir(exist_ok=True)
    jobs = [(schedule, seed, args.steps, folder) for seed in (0, 1) for schedule in ("cosine", "linear")]
    with mp.get_context("spawn").Pool(args.workers) as pool:
        histories = pool.map(run, jobs, chunksize=1)
    Path("results").mkdir(exist_ok=True)
    (folder / "losses.json").write_text(json.dumps(histories))


if __name__ == "__main__":
    main()
