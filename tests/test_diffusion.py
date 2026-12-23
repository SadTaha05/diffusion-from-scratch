import math

import pytest
import torch

from ddpm.diffusion import SCHEDULES, Diffusion
from ddpm.metrics import extrapolated_distance, frechet_distance
from ddpm.train import update_average
from ddpm.unet import UNet


class PerfectModel:
    """The best possible noise predictor when every pixel is drawn from N(mean, std^2).

    For such data the answer is known exactly, so the samplers can be checked against
    the truth without training anything.
    """
    no_label = 10

    def __init__(self, diffusion, mean, std):
        self.a_bar, self.mean, self.std = diffusion.alpha_bar, mean, std

    def __call__(self, x, t, labels):
        a = self.a_bar[t].view(-1, 1, 1, 1)
        variance = a * self.std ** 2 + 1 - a
        return (1 - a).sqrt() * (x - a.sqrt() * self.mean) / variance


@pytest.mark.parametrize("name", SCHEDULES)
def test_schedule_goes_from_clean_to_noise(name):
    a = Diffusion(name).alpha_bar
    assert (a[1:] < a[:-1]).all()
    assert a[0] > 0.999 and a[-1] < 1e-4


def test_adding_noise_gives_the_right_mean_and_variance():
    d = Diffusion("linear")
    torch.manual_seed(0)
    x0, t = torch.full((20000, 1, 1, 1), 0.7), torch.full((20000,), 300)
    x = d.add_noise(x0, t, torch.randn_like(x0))
    a = d.alpha_bar[300].item()
    assert x.mean().item() == pytest.approx(0.7 * math.sqrt(a), abs=0.02)
    assert x.var().item() == pytest.approx(1 - a, abs=0.02)


@pytest.mark.parametrize("name", SCHEDULES)
@pytest.mark.parametrize("eta, count", [(0.0, 100), (0.0, 1000), (1.0, 1000)])
def test_samplers_recover_a_known_distribution(name, eta, count):
    d = Diffusion(name)
    model = PerfectModel(d, mean=0.4, std=0.3)
    x = d.sample(model, torch.zeros(400).long(), count=count, eta=eta, clip=False,
                 generator=torch.Generator().manual_seed(0), shape=(1, 8, 8))
    assert x.mean().item() == pytest.approx(0.4, abs=0.02)
    assert x.std().item() == pytest.approx(0.3, abs=0.02)


def test_ddpm_noise_matches_the_paper_formula():
    """With all 1000 steps, eta = 1 must give beta_tilde = beta (1 - a_prev) / (1 - a)."""
    a = Diffusion("linear").alpha_bar.double()
    beta = SCHEDULES["linear"](1000)
    t = torch.arange(1, 1000)
    ours = (1 - a[t - 1]) / (1 - a[t]) * (1 - a[t] / a[t - 1])
    paper = beta[t] * (1 - a[t - 1]) / (1 - a[t])
    assert torch.allclose(ours, paper, rtol=5e-3)


def test_ddim_is_deterministic_and_ddpm_is_not():
    d = Diffusion("cosine")
    model, labels = PerfectModel(d, 0.0, 0.5), torch.zeros(4).long()

    def run(eta, seed):
        torch.manual_seed(seed)
        start = torch.Generator().manual_seed(1)
        return d.sample(model, labels, count=20, eta=eta, generator=start)
    assert torch.equal(run(0.0, 1), run(0.0, 2))
    assert not torch.allclose(run(0.0, 1), run(1.0, 1))


def test_guidance_one_equals_the_plain_formula():
    torch.manual_seed(0)
    model = UNet(width=16)
    torch.nn.init.normal_(model.out.weight)     # it starts at zero, which would hide errors
    for m in model.modules():
        if hasattr(m, "conv2"):
            torch.nn.init.normal_(m.conv2.weight, std=0.1)
    x, labels = torch.randn(3, 1, 28, 28), torch.tensor([1, 2, 3])
    plain = Diffusion.predict_noise(model, x, 10, labels, 1)
    near = Diffusion.predict_noise(model, x, 10, labels, 1 + 1e-6)
    assert torch.allclose(plain, near, atol=1e-3)
    assert not torch.allclose(plain, Diffusion.predict_noise(model, x, 10, labels, 3), atol=1e-3)


def test_unet_shape_and_condition():
    torch.manual_seed(0)
    model = UNet(width=16)
    x = torch.randn(2, 1, 28, 28)
    out = model(x, torch.tensor([5, 900]), torch.tensor([0, 10]))
    assert out.shape == x.shape
    assert out.abs().max() == 0                 # zero-initialised output layer


def test_frechet_distance_against_the_formula():
    torch.manual_seed(0)
    a = torch.randn(50000, 4).double()
    assert frechet_distance(a, a) == pytest.approx(0, abs=1e-6)
    assert frechet_distance(a, a + 2) == pytest.approx(16, rel=0.01)        # 4 dims * 2^2
    assert frechet_distance(a, a * 3) == pytest.approx(16, rel=0.03)        # 4 dims * (3-1)^2


def test_moving_average():
    avg, model = torch.nn.Linear(1, 1, bias=False), torch.nn.Linear(1, 1, bias=False)
    avg.weight.data.fill_(0.0)
    model.weight.data.fill_(1.0)
    update_average(avg, model, 0.9)
    assert avg.weight.item() == pytest.approx(0.1)


def test_extrapolation_removes_most_of_the_small_sample_bias():
    rng = torch.Generator().manual_seed(0)
    real = torch.randn(50000, 16, generator=rng, dtype=torch.float64)
    plain, extrapolated = [], []
    for _ in range(10):
        same = torch.randn(200, 16, generator=rng, dtype=torch.float64)   # true distance: 0
        plain.append(frechet_distance(same, real))
        extrapolated.append(extrapolated_distance(same, real, generator=rng))
    assert sum(plain) / 10 > 0.3
    assert abs(sum(extrapolated) / 10) < 0.25 * sum(plain) / 10
