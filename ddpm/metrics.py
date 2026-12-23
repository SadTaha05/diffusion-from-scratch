"""Measure generated images with a small classifier trained on Fashion-MNIST.

The usual quality score, FID, compares features from a large ImageNet network. That
network was made for colour photos, so here the features come from a classifier trained
on this dataset. The formula is the same, but the numbers can NOT be compared with
published FID values. In the results the score is called FD, "Frechet distance".
"""
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from . import data


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()

        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1, bias=False), nn.BatchNorm2d(b), nn.ReLU())
        self.body = nn.Sequential(block(1, 32), block(32, 32), nn.MaxPool2d(2),
                                  block(32, 64), block(64, 64), nn.MaxPool2d(2),
                                  block(64, 64), nn.AdaptiveAvgPool2d(1), nn.Flatten())
        self.head = nn.Linear(64, 10)

    def forward(self, x):
        return self.head(self.body(x))


def get_classifier(path="results/classifier.pt", epochs=5):
    """Load the classifier, or train it the first time (a few minutes)."""
    model = Classifier()
    if Path(path).exists():
        model.load_state_dict(torch.load(path, weights_only=True))
        return model.eval()
    torch.manual_seed(0)
    x, y = data.load("train")
    steps = epochs * (len(x) // 128)
    opt = torch.optim.AdamW(model.parameters(), weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=5e-3, total_steps=steps)
    for _ in range(epochs):
        for idx in torch.randperm(len(x))[:len(x) // 128 * 128].split(128):
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            schedule.step()
    model.eval()
    torch.save(model.state_dict(), path)
    return model


@torch.no_grad()
def features_and_labels(classifier, x):
    """64 features per image, and the class the classifier sees in it."""
    feats = torch.cat([classifier.body(b) for b in x.split(500)])
    return feats.double(), classifier.head(feats).argmax(1)


def summary(features):
    """Mean and covariance of a feature cloud."""
    return features.mean(0), torch.cov(features.T)


def frechet_distance(a, b):
    """Distance between two feature clouds, each summarised by a mean and a covariance:

        |mean_a - mean_b|^2 + trace(C_a + C_b - 2 (C_a C_b)^(1/2))

    The trace of the matrix square root is the sum of the square roots of the
    eigenvalues of C_a C_b. `a` and `b` are features, or summaries computed earlier.
    """
    (mean_a, cov_a), (mean_b, cov_b) = (v if isinstance(v, tuple) else summary(v) for v in (a, b))
    eigenvalues = torch.linalg.eigvals(cov_a @ cov_b).real.clamp(min=0)
    distance = (mean_a - mean_b).square().sum()
    return (distance + cov_a.trace() + cov_b.trace() - 2 * eigenvalues.sqrt().sum()).item()


def extrapolated_distance(a, b, points=6, generator=None):
    """Estimate the Frechet distance that infinitely many images would give.

    Chong and Forsyth (CVPR 2020) noticed that the score falls along a straight line in
    1 / n. So: measure it with several n, fit a line, and read its value at 1 / n = 0.
    """
    sizes = torch.linspace(len(a) // 4, len(a), points).long().tolist()
    x = torch.tensor([1 / n for n in sizes], dtype=torch.float64)
    y = torch.tensor([frechet_distance(a[torch.randperm(len(a), generator=generator)[:n]], b) for n in sizes],
                     dtype=torch.float64)
    slope = ((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum()
    return (y.mean() - slope * x.mean()).item()
