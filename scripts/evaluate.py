"""Run every comparison and save the numbers in results/results.json.

Images are generated in parallel, one process per core. The score is FD: a Frechet
distance between generated and real images (see ddpm/metrics.py). Lower is better.
"""
import argparse
import json
import multiprocessing as mp
import random
import statistics as st
import time
from itertools import combinations
from pathlib import Path

import torch

from ddpm import data
from ddpm.diffusion import Diffusion
from ddpm.metrics import extrapolated_distance, features_and_labels, frechet_distance, get_classifier, summary
from ddpm.unet import UNet

FINAL = 8000


def load_model(name, weights="average", folder="checkpoints"):
    model = UNet()
    model.load_state_dict(torch.load(f"{folder}/{name}.pt", weights_only=True)[weights])
    return model.to(memory_format=torch.channels_last).eval()


class FastModel:
    """The same network, compiled and in 16-bit arithmetic: 2.6 times faster on our CPU.

    Compiling takes a while, so each process does it once and then only swaps weights.
    """
    network, compiled, no_label = None, None, 10

    def __init__(self, name, weights):
        if FastModel.network is None:
            FastModel.network = load_model(name, weights)
            FastModel.compiled = torch.compile(FastModel.network)
        FastModel.network.load_state_dict(load_model(name, weights).state_dict())

    def __call__(self, x, t, labels):
        with torch.autocast("cpu", torch.bfloat16):
            return FastModel.compiled(x, t, labels).float()


def _generate(job):
    torch.set_num_threads(1)
    schedule = job["name"].split("_")[0]
    model = (FastModel if job["fast"] else load_model)(job["name"], job["weights"])
    labels = torch.arange(job["n"]) % 10
    return Diffusion(schedule).sample(
        model, labels, count=job["count"], eta=job["eta"], guidance=job["guidance"],
        generator=torch.Generator().manual_seed(job["seed"]))


class Lab:
    """Generates images, measures them, and remembers the real images' features."""

    def __init__(self, pool, fast=False):
        self.pool, self.fast = pool, fast
        self.classifier = get_classifier()
        x, y = data.load("train")
        train_features, _ = features_and_labels(self.classifier, x)
        self.real = summary(train_features)
        self.real_spread = self.spread(train_features, y)
        self.test_features, seen = features_and_labels(self.classifier, data.load("test")[0])
        self.test_accuracy = (seen == data.load("test")[1]).float().mean().item()

    def generate(self, name, n=2000, weights="average", count=50, eta=0.0, guidance=1.0, seed=0):
        chunk = 50                              # small batches stay in the CPU cache
        jobs = [dict(name=name, weights=weights, n=chunk, count=count, eta=eta, guidance=guidance,
                     seed=seed * 1000 + i, fast=self.fast) for i in range(n // chunk)]
        x = torch.cat(self.pool.map(_generate, jobs, chunksize=1))
        return x, torch.arange(chunk).remainder(10).repeat(n // chunk)

    def measure(self, x, labels):
        feats, seen = features_and_labels(self.classifier, x)
        # Diversity: how spread out the images of one class are, compared with real ones (= 1).
        return {"fd": frechet_distance(feats, self.real),
                "label_accuracy": (seen == labels).float().mean().item(),
                "diversity": self.spread(feats, labels) / self.real_spread, "n": len(x)}, feats

    @staticmethod
    def spread(feats, labels):
        return st.mean(torch.cov(feats[labels == c].T).trace().item() for c in range(10))


def kendall_tau(a, b):
    pairs = list(combinations(range(len(a)), 2))
    total = 0
    for i, j in pairs:
        product = (a[i] - a[j]) * (b[i] - b[j])
        total += (product > 0) - (product < 0)
    return total / len(pairs)


def real_floor(lab, n=2000):
    """The score of real test images: the best score a perfect model could expect."""
    rng = torch.Generator().manual_seed(0)
    return st.mean(frechet_distance(lab.test_features[torch.randperm(10000, generator=rng)[:n]],
                                    lab.real) for _ in range(5))


def schedules_and_averaging(lab):
    rows = []
    for name in ("cosine_s0", "cosine_s1", "linear_s0", "linear_s1"):
        for step in (1000, 2000, 4000, FINAL):
            for weights, eta in (("average", 0.0), ("average", 1.0), ("model", 0.0)):
                x, y = lab.generate(f"{name}_{step}", weights=weights, eta=eta)
                rows.append({"name": name, "step": step, "weights": weights,
                             "sampler": "DDPM" if eta else "DDIM", **lab.measure(x, y)[0]})
                print(rows[-1], flush=True)
    return rows


def samplers(lab, name):
    rows = []
    for eta, counts in ((0.0, (5, 10, 20, 50, 100)), (1.0, (5, 10, 20, 50, 100, 250, 1000))):
        for count in counts:
            start = time.time()
            x, y = lab.generate(name, count=count, eta=eta, seed=1)
            rows.append({"sampler": "DDPM" if eta else "DDIM", "count": count,
                         "seconds": round(time.time() - start, 1), **lab.measure(x, y)[0]})
            print(rows[-1], flush=True)
    return rows


def guidance(lab, name):
    rows = []
    for eta in (0.0, 1.0):
        for g in (1.0, 1.5, 2.0, 3.0, 5.0):
            x, y = lab.generate(name, eta=eta, guidance=g, seed=2)
            rows.append({"sampler": "DDPM" if eta else "DDIM", "guidance": g, **lab.measure(x, y)[0]})
            print(rows[-1], flush=True)
    return rows


def score_reliability(lab):
    """How many images does the score need before it can rank models?

    16 candidates (4 runs x 4 moments in training). The reference ranking uses 4,000
    images each. Smaller sets are drawn from 2,000 OTHER images, so that the two scores
    never share an image.
    """
    names = [f"{schedule}_s{seed}_{step}" for schedule in ("cosine", "linear") for seed in (0, 1)
             for step in (1000, 2000, 4000, FINAL)]
    reference, small = [], []
    for name in names:
        x, y = lab.generate(name, n=6000, count=20, seed=3)
        feats = lab.measure(x, y)[1]
        order = torch.randperm(6000, generator=torch.Generator().manual_seed(0))
        reference.append(frechet_distance(feats[order[:4000]], lab.real))
        small.append(feats[order[4000:]])
        print(name, reference[-1], flush=True)
    # The hard case: only the 8 models that trained longest, whose scores are close.
    late = [i for i, n in enumerate(names) if n.endswith(("_4000", "_8000"))]
    rows, rng = [], random.Random(0)
    for n in (100, 200, 500, 1000, 2000):
        scores, straight = [], []
        for repeat in range(20 if n < 2000 else 1):
            pick = torch.tensor(rng.sample(range(2000), n))
            scores.append([frechet_distance(f[pick], lab.real) for f in small])
            straight.append([extrapolated_distance(f[pick], lab.real,
                                                   generator=torch.Generator().manual_seed(repeat)) for f in small])
        rows.append({
            "n": n, "mean_score": st.mean(st.mean(s) for s in scores),
            "tau": [kendall_tau(s, reference) for s in scores],
            "tau_late": [kendall_tau([s[i] for i in late], [reference[i] for i in late]) for s in scores],
            "tau_extrapolated": [kendall_tau(s, reference) for s in straight],
            "scores": scores, "extrapolated": straight})
        print(n, rows[-1]["mean_score"], st.mean(rows[-1]["tau"]), st.mean(rows[-1]["tau_late"]),
              st.mean(rows[-1]["tau_extrapolated"]), flush=True)
    return {"names": names, "reference": reference, "rows": rows}


@torch.no_grad()
def loss_by_time(lab):
    """How hard is it to guess the noise at each step? 1,000 test images, final models."""
    x0, labels = (v[:1000] for v in data.load("test"))
    rows = []
    for schedule in ("cosine", "linear"):
        model, diffusion = load_model(f"{schedule}_s0_{FINAL}"), Diffusion(schedule)
        noise = torch.randn(x0.shape, generator=torch.Generator().manual_seed(0))
        for step in [0, 10, 25, *range(50, 1000, 50), 999]:
            t = torch.full((len(x0),), step)
            error = (model(diffusion.add_noise(x0, t, noise), t, labels) - noise).square().mean().item()
            rows.append({"schedule": schedule, "t": step, "loss": error})
    return rows


def copying(lab, name):
    """Does the model copy training images? Compare distances to the nearest one."""
    train_x = data.load("train")[0].flatten(1)
    test_x = data.load("test")[0].flatten(1)[:1000]
    made, _ = lab.generate(name, n=1000, seed=4)
    nearest = {}
    for label, x in (("generated", made.flatten(1)), ("real test images", test_x)):
        d, idx = torch.cdist(x, train_x).min(1)
        nearest[label] = d.tolist()
        if label == "generated":
            torch.save({"images": made, "nearest": idx}, "checkpoints/copying.pt")
    return nearest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--only", nargs="*", help="run only these parts")
    p.add_argument("--fast", action="store_true", help="compile the network (needs a C++ compiler)")
    args = p.parse_args()
    path = Path("results/results.json")
    out = json.loads(path.read_text()) if path.exists() else {}
    with mp.get_context("spawn").Pool(args.workers) as pool:
        lab = Lab(pool, args.fast)
        best = f"cosine_s0_{FINAL}"
        parts = {
            "real": lambda: {"fd": real_floor(lab), "classifier_accuracy": lab.test_accuracy},
            "schedules": lambda: schedules_and_averaging(lab),
            "loss_by_time": lambda: loss_by_time(lab),
            "samplers": lambda: samplers(lab, best),
            "guidance": lambda: guidance(lab, best),
            "reliability": lambda: score_reliability(lab),
            "copying": lambda: copying(lab, best),
        }
        for part in args.only or parts:
            print("==", part, flush=True)
            out[part] = parts[part]()
            path.write_text(json.dumps(out))


if __name__ == "__main__":
    main()
