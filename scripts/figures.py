"""Print the result tables and draw every figure of the README."""
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from ddpm import data
from ddpm.diffusion import Diffusion
from scripts.evaluate import FINAL, load_model

BLUE, ORANGE, INK, GRAY, GRID = "#2a78d6", "#eb6834", "#33332f", "#8a8982", "#e4e3de"
COLORS = {"cosine": BLUE, "linear": ORANGE, "DDIM": BLUE, "DDPM": ORANGE}
plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#b5b4ad",
    "xtick.color": INK, "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True, "legend.frameon": False,
    "savefig.dpi": 160, "savefig.bbox": "tight", "axes.titlelocation": "left",
})


def save(fig, name):
    fig.savefig(f"results/{name}.png")
    plt.close(fig)


def show_images(rows, row_labels, column_labels, name, size=0.8):
    """Draw a grid of images. `rows` is a list of rows, each a list of 1x28x28 images."""
    fig, axes = plt.subplots(len(rows), len(rows[0]), figsize=(size * len(rows[0]), size * len(rows)),
                             squeeze=False, gridspec_kw={"wspace": 0.05, "hspace": 0.05})
    for r, row in enumerate(rows):
        for c, image in enumerate(row):
            ax = axes[r, c]
            ax.imshow(image[0], cmap="gray_r", vmin=-1, vmax=1)
            ax.set(xticks=[], yticks=[])
            ax.spines[:].set_visible(False)
            if c == 0 and row_labels:
                ax.set_ylabel(row_labels[r], rotation=0, ha="right", va="center")
            if r == 0 and column_labels:
                ax.set_title(column_labels[c], fontsize=9, loc="center")
    save(fig, name)


def pictures():
    model = load_model(f"cosine_s0_{FINAL}")
    diffusion = Diffusion("cosine")
    rng = lambda seed: torch.Generator().manual_seed(seed)

    # 1. Adding noise: the same shoe under both schedules.
    x, y = data.load("test")
    shoe = x[y == 9][:1]
    noise = torch.randn(shoe.shape, generator=rng(0))
    times = [0, 100, 200, 300, 400, 500, 600, 700, 800, 999]
    rows = [[Diffusion(s).add_noise(shoe, torch.tensor([t]), noise)[0] for t in times]
            for s in ("linear", "cosine")]
    show_images(rows, ["linear", "cosine"], [f"t={t}" for t in times], "adding_noise")

    # 2. Ten samples of every class, with DDPM and a little guidance.
    labels = torch.arange(10).repeat_interleave(10)
    images = diffusion.sample(model, labels, count=50, eta=1.0, guidance=1.5, generator=rng(0))
    show_images([list(images[labels == c]) for c in range(10)], data.CLASSES, None, "samples")

    # 3. The network's guess of the clean image while it removes noise.
    labels = torch.tensor([0, 1, 5, 8, 9])
    keep = (0, 2, 5, 10, 15, 20, 30, 40, 49)
    _, kept = diffusion.sample(model, labels, count=50, generator=rng(1), keep=keep)
    show_images([[k[i] for k in kept] for i in range(5)], [data.CLASSES[c] for c in labels],
                [f"step {k + 1}" for k in keep], "denoising")

    # 4. Guidance: same starting noise, stronger and stronger label.
    labels = torch.tensor([6] * 10)
    strengths = (0, 1, 2, 5)
    rows = [list(diffusion.sample(model, labels, count=50, guidance=g, generator=rng(2))) for g in strengths]
    show_images(rows, [f"guidance {g}" for g in strengths], None, "guidance_samples")

    # 5. The two samplers, from the same starting noise.
    labels = torch.arange(10)
    rows = [list(diffusion.sample(model, labels, count=n, eta=eta, generator=rng(3)))
            for eta in (0.0, 1.0) for n in (10, 50, 100)]
    show_images(rows, [f"{s}, {n} steps" for s in ("DDIM", "DDPM") for n in (10, 50, 100)], None, "sampler_images")

    # 6. Are samples copies? Each generated image above its nearest training image.
    found = torch.load("checkpoints/copying.pt", weights_only=True)
    train_x = data.load("train")[0]
    show_images([list(found["images"][:10]), list(train_x[found["nearest"][:10]])],
                ["generated", "nearest in\ntraining set"], None, "nearest_training_images")


def table(header, rows):
    print("\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(v) for v in row) + " |")


def charts(r):
    floor = r["real"]["fd"]
    print(f"\nReal test images: FD {floor:.3f}. Classifier test accuracy: {r['real']['classifier_accuracy']:.4f}")

    def floor_line(ax):
        ax.axhline(floor, color=GRAY, lw=1.2, ls="--")
        ax.annotate("real images", (1, floor), xycoords=("axes fraction", "data"), ha="right", va="bottom",
                    xytext=(0, 2), textcoords="offset points", color=INK, fontsize=9)

    # Schedules and weight averaging, side by side with one shared axis.
    rows = r["schedules"]
    steps = sorted({row["step"] for row in rows})
    pick = lambda s, w, k, sampler="DDIM": [
        row["fd"] for row in rows
        if row["name"].startswith(s) and (row["weights"], row["step"], row["sampler"]) == (w, k, sampler)]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.5), sharey=True, gridspec_kw={"wspace": 0.17})
    settings = (("model", "DDIM", "Weights as trained, DDIM"), ("average", "DDIM", "Averaged weights, DDIM"),
                ("average", "DDPM", "Averaged weights, DDPM"))
    for ax, (weights, sampler, title) in zip(axes, settings):
        for schedule in ("cosine", "linear"):
            values = [pick(schedule, weights, k, sampler) for k in steps]
            ax.plot(steps, [st.mean(v) for v in values], color=COLORS[schedule], lw=2, label=schedule)
            for v, k in zip(values, steps):
                ax.scatter([k] * len(v), v, s=22, color=COLORS[schedule], edgecolor="white", lw=0.6, zorder=3)
        floor_line(ax)
        ax.set(xscale="log", yscale="log", xlabel="Training steps", title=title)
        ax.title.set_fontsize(10)
        ax.set_xticks(steps, [f"{k:,}" for k in steps])
        ax.minorticks_off()
    axes[0].set_ylabel("FD (log scale, lower is better)")
    axes[0].legend(title="Noise schedule", loc="lower left", bbox_to_anchor=(0, 0.1))
    save(fig, "schedules")
    table(["Training steps", "Weights", "Sampler", "Cosine (2 runs)", "Linear (2 runs)"],
          [[k, "average" if w == "average" else "as trained", sampler]
           + [" / ".join(f"{v:.2f}" for v in pick(s, w, k, sampler)) for s in ("cosine", "linear")]
           for k in steps for w, sampler, _ in settings])

    # Error at each noise level.
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for schedule in ("cosine", "linear"):
        part = [row for row in r["loss_by_time"] if row["schedule"] == schedule]
        ax.plot([p["t"] for p in part], [p["loss"] for p in part], color=COLORS[schedule], lw=2, label=schedule)
    ax.set(xlabel="Diffusion step t (0 = clean image, 999 = pure noise)", ylabel="Error of the predicted noise",
           yscale="log", title="Where the network finds the task hard")
    ax.legend(title="Noise schedule")
    save(fig, "loss_by_time")

    # Samplers.
    rows = r["samplers"]
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    for sampler in ("DDIM", "DDPM"):
        part = [row for row in rows if row["sampler"] == sampler]
        ax.plot([p["count"] for p in part], [p["fd"] for p in part], color=COLORS[sampler], lw=2, marker="o",
                markeredgecolor="white", ms=7, label=sampler)
    floor_line(ax)
    counts = sorted({row["count"] for row in rows})
    ax.set(xscale="log", yscale="log", xlabel="Denoising steps", ylabel="FD (log scale, lower is better)",
           title="Quality against number of denoising steps")
    ax.set_xticks(counts, counts)
    ax.minorticks_off()
    ax.legend()
    save(fig, "samplers")
    table(["Sampler", "Steps", "FD", "Label accuracy", "Diversity", "Seconds for 2,000 images"],
          [[p["sampler"], p["count"], f"{p['fd']:.2f}", f"{100 * p['label_accuracy']:.1f}%",
            f"{p['diversity']:.2f}", f"{p['seconds']:.0f}"] for p in rows])

    # Guidance: three measures, three small charts.
    rows = r["guidance"]
    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.1), gridspec_kw={"wspace": 0.3})
    for ax, key, title in zip(axes, ("fd", "label_accuracy", "diversity"),
                              ("FD (lower is better)", "Images that match their label", "Diversity (real images = 1)")):
        for sampler in ("DDIM", "DDPM"):
            part = [p for p in rows if p["sampler"] == sampler]
            ax.plot([p["guidance"] for p in part], [p[key] for p in part], color=COLORS[sampler], lw=2,
                    marker="o", markeredgecolor="white", ms=7, label=sampler)
        ax.set(xlabel="Guidance strength", title=title)
        ax.title.set_fontsize(10)
    axes[0].legend()
    axes[1].set_yticks([0.85, 0.9, 0.95, 1.0])
    axes[1].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1, decimals=0))
    save(fig, "guidance")
    table(["Sampler", "Guidance", "FD", "Label accuracy", "Diversity"],
          [[p["sampler"], p["guidance"], f"{p['fd']:.2f}", f"{100 * p['label_accuracy']:.1f}%", f"{p['diversity']:.2f}"] for p in rows])

    # Reliability of the score.
    part = r["reliability"]
    rows, ns = part["rows"], [row["n"] for row in part["rows"]]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.7), gridspec_kw={"wspace": 0.28})
    best = part["names"].index(f"cosine_s0_{FINAL}")
    for key, color, label in (("scores", BLUE, "plain score"), ("extrapolated", ORANGE, "extrapolated score")):
        axes[0].plot(ns, [st.mean(s[best] for s in row[key]) for row in rows], color=color, lw=2, marker="o",
                     markeredgecolor="white", ms=7, label=label)
        axes[0].fill_between(ns, [min(s[best] for s in row[key]) for row in rows],
                             [max(s[best] for s in row[key]) for row in rows], color=color, alpha=0.15, lw=0)
    axes[0].legend()
    axes[0].set(xlabel="Images used", ylabel="FD of one model", title="The same model looks worse with few images")
    for key, color, label in (("tau", BLUE, "all 16 models"), ("tau_late", ORANGE, "the 8 best trained")):
        axes[1].plot(ns, [st.mean(row[key]) for row in rows], color=color, lw=2, marker="o",
                     markeredgecolor="white", ms=7, label=label)
        axes[1].fill_between(ns, [min(row[key]) for row in rows], [max(row[key]) for row in rows],
                             color=color, alpha=0.15, lw=0)
    axes[1].set(xlabel="Images used", ylabel="Kendall tau", ylim=(None, 1.02),
                title="Agreement with the ranking from 4,000 images")
    axes[1].legend(loc="lower right")
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks(ns, ns)
        ax.minorticks_off()
        ax.title.set_fontsize(10)
    save(fig, "score_reliability")
    span = lambda v: f"{st.mean(v):.2f} ({min(v):.2f} to {max(v):.2f})"
    table(["Images per model", "FD of one model", "Extrapolated FD", "Tau, all 16 models", "Tau, 8 best trained",
           "Tau, all 16, extrapolated"],
          [[row["n"], span([s[best] for s in row["scores"]]), span([s[best] for s in row["extrapolated"]]),
            span(row["tau"]), span(row["tau_late"]), span(row["tau_extrapolated"])] for row in rows])
    table(["Model", "Reference FD (4,000 images)"],
          sorted(([n, f"{v:.3f}"] for n, v in zip(part["names"], part["reference"])), key=lambda p: float(p[1])))

    # Copying.
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    for (label, values), color in zip(r["copying"].items(), (BLUE, ORANGE)):
        ax.hist(values, bins=40, range=(0, 16), histtype="step", lw=2, color=color, label=label)
        print(f"\nNearest training image, {label}: median {st.median(values):.2f}, smallest {min(values):.2f}")
    ax.set(xlabel="Distance to the nearest training image", ylabel="Images (of 1,000)",
           title="Generated images are not copies if the curves overlap")
    ax.legend()
    save(fig, "copying")


if __name__ == "__main__":
    if Path("checkpoints/copying.pt").exists():
        pictures()
    charts(json.loads(Path("results/results.json").read_text()))
