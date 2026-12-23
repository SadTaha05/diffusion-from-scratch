"""Draw new clothes with the trained model that comes with this repository.

    python -m scripts.generate --item Sandal --count 8
"""
import argparse

import torch

from ddpm.data import CLASSES
from ddpm.diffusion import Diffusion
from ddpm.unet import UNet
from scripts.figures import show_images


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--item", choices=CLASSES, default="Sandal")
    p.add_argument("--count", type=int, default=8, help="how many images")
    p.add_argument("--steps", type=int, default=50, help="denoising steps")
    p.add_argument("--sampler", choices=("ddim", "ddpm"), default="ddpm")
    p.add_argument("--guidance", type=float, default=1.5)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()

    model = UNet()
    model.load_state_dict(torch.load("results/model.pt", weights_only=True))
    labels = torch.full((args.count,), CLASSES.index(args.item))
    images = Diffusion("cosine").sample(
        model.eval(), labels, count=args.steps, eta=float(args.sampler == "ddpm"),
        guidance=args.guidance, generator=torch.Generator().manual_seed(args.seed))
    show_images([list(images)], None, None, "my_images", size=1.2)
    print("saved results/my_images.png")


if __name__ == "__main__":
    main()
