"""The mathematics of diffusion: adding noise, the training loss, and two samplers.

Notation follows the DDPM paper (Ho et al., 2020). Time runs from t = 0 (almost
clean) to t = T - 1 (almost pure noise).

    beta_t       how much noise step t adds
    alpha_t      = 1 - beta_t
    alpha_bar_t  = alpha_0 * ... * alpha_t      (how much of the image is left)
"""
import math

import torch
from torch.nn import functional as F


def linear_betas(steps):
    """Schedule of the DDPM paper."""
    return torch.linspace(1e-4, 0.02, steps, dtype=torch.float64)


def cosine_betas(steps, s=0.008):
    """Schedule of Nichol and Dhariwal (2021): destroys the image more gradually."""
    t = torch.linspace(0, 1, steps + 1, dtype=torch.float64)
    alpha_bar = torch.cos((t + s) / (1 + s) * math.pi / 2) ** 2
    return (1 - alpha_bar[1:] / alpha_bar[:-1]).clamp(max=0.999)


SCHEDULES = {"linear": linear_betas, "cosine": cosine_betas}


class Diffusion:
    def __init__(self, schedule="cosine", steps=1000):
        self.steps = steps
        betas = SCHEDULES[schedule](steps)
        self.alpha_bar = torch.cumprod(1 - betas, dim=0).float()

    def add_noise(self, x0, t, noise):
        """Jump straight to step t:  x_t = sqrt(a_bar) x0 + sqrt(1 - a_bar) noise."""
        a = self.alpha_bar[t].view(-1, 1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model, x0, labels, drop_label=0.1):
        """Pick a random step, add noise, and ask the model to guess that noise.

        Some labels are replaced by "no label", so that one network learns both the
        conditional and the unconditional model. Guidance needs both.
        """
        t = torch.randint(0, self.steps, (len(x0),))
        noise = torch.randn_like(x0)
        dropped = torch.rand(len(x0)) < drop_label
        labels = torch.where(dropped, torch.full_like(labels, model.no_label), labels)
        return F.mse_loss(model(self.add_noise(x0, t, noise), t, labels), noise)

    def timesteps(self, count):
        """`count` evenly spaced steps, from the noisiest to the cleanest."""
        return torch.linspace(self.steps - 1, 0, count).round().long().tolist()

    @torch.no_grad()
    def sample(self, model, labels, count=50, eta=0.0, guidance=1.0, generator=None, clip=True,
               shape=(1, 28, 28), keep=()):
        """Turn pure noise into images.

        count     number of denoising steps, i.e. network calls (two each with guidance)
        eta       0 = DDIM (no new noise); 1 = DDPM (fresh noise at every step)
        guidance  1 = plain conditional model; larger = follow the label more strongly
        keep      step numbers whose predicted clean image should be returned too
        """
        x = torch.randn((len(labels), *shape), generator=generator)
        kept = []
        ts = self.timesteps(count)
        for i, t in enumerate(ts):
            a = self.alpha_bar[t]
            a_next = self.alpha_bar[ts[i + 1]] if i + 1 < len(ts) else torch.tensor(1.0)
            eps = self.predict_noise(model, x, t, labels, guidance)

            x0 = (x - (1 - a).sqrt() * eps) / a.sqrt()     # the clean image this implies
            if clip:
                x0 = x0.clamp(-1, 1)
                eps = (x - a.sqrt() * x0) / (1 - a).sqrt()  # keep eps consistent with x0
            if i in keep:
                kept.append(x0)

            # Variance of the fresh noise. With eta = 1 this is the exact DDPM posterior.
            sigma = eta * ((1 - a_next) / (1 - a) * (1 - a / a_next)).sqrt()
            x = a_next.sqrt() * x0 + (1 - a_next - sigma ** 2).clamp(min=0).sqrt() * eps
            if sigma > 0:
                x = x + sigma * torch.randn(x.shape, generator=generator)
        return (x, kept) if keep else x

    @staticmethod
    def predict_noise(model, x, t, labels, guidance):
        t = torch.full((len(x),), t)
        if guidance == 1:
            return model(x, t, labels)
        # Classifier-free guidance: move away from "no label", towards the label.
        none = torch.full_like(labels, model.no_label)
        with_label, without = model(torch.cat([x, x]), torch.cat([t, t]),
                                    torch.cat([labels, none])).chunk(2)
        return without + guidance * (with_label - without)
