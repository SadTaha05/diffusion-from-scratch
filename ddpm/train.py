"""Train one diffusion model."""
import copy
import time

import torch

from . import data
from .diffusion import Diffusion
from .unet import UNet


@torch.no_grad()
def update_average(average, model, decay):
    """Exponential moving average of the weights. Sampling uses this smoother copy."""
    for a, p in zip(average.parameters(), model.parameters()):
        a.lerp_(p, 1 - decay)


def train(schedule="cosine", seed=0, steps=8000, batch=64, width=32, lr=1e-3, decay=0.999,
          log=print, on_checkpoint=None, checkpoints=()):
    torch.manual_seed(seed)
    x, y = data.load("train")
    diffusion, model = Diffusion(schedule), UNet(width).to(memory_format=torch.channels_last)
    average = copy.deepcopy(model)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    # Short warm-up, then a straight line down to zero.
    rate = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 200, 1 - s / steps))
    history, running, start = [], 0.0, time.time()
    for step in range(1, steps + 1):
        idx = torch.randint(0, len(x), (batch,))
        # No mirrored images: all shoes in this dataset point the same way.
        loss = diffusion.loss(model, x[idx], y[idx])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        rate.step()
        update_average(average, model, min(decay, (1 + step) / (10 + step)))
        running += loss.item()
        if step % 100 == 0:
            history.append({"step": step, "loss": running / 100})
            running = 0.0
            if step % 500 == 0:
                log(f"{schedule} seed {seed}: step {step}/{steps}, loss {history[-1]['loss']:.4f}, "
                    f"{(time.time() - start) / 60:.1f} min")
        if step in checkpoints:
            on_checkpoint(step, model, average)
    return model, average, history
