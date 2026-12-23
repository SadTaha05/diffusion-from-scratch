# Diffusion model from scratch

A small image generator, written in plain PyTorch without any diffusion library. It learns from 60,000 pictures of clothes ([Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)) and then draws new ones from pure noise. Everything was trained on 4 CPU cores, with no GPU.

![Ten generated images of every class](results/samples.png)

*None of these images exist in the dataset. Averaged weights, DDPM with 50 steps, guidance 1.5, not hand-picked.*

The model is only the start. The project uses it to test five common beliefs about diffusion models:

| Question | Short answer in this setting |
|---|---|
| [Is the cosine noise schedule better?](#1-noise-schedules-and-averaged-weights) | Yes with the DDPM sampler. With DDIM the two schedules tie |
| [Are averaged weights better?](#1-noise-schedules-and-averaged-weights) | Usually in the middle of training. At the end there is no gain |
| [How many denoising steps are needed?](#2-samplers-and-number-of-steps) | About 50. Going from 50 to 1,000 changes almost nothing |
| [Does guidance help?](#3-guidance) | A little helps a lot, too much makes images worse and more alike |
| [Can the quality score be trusted with few images?](#4-can-the-quality-score-be-trusted) | Yes for models that differ a lot, no for models that are close |

**New to diffusion?** [docs/explained.md](docs/explained.md) goes through the maths step by step and links each formula to its line of code.

## How it works

1. **Add noise.** A clean image is mixed with noise at one of 1,000 levels, from almost clean to pure noise.
2. **Learn to undo it.** A small network sees the noisy image, the noise level and the class, and guesses the noise. The loss is plain mean squared error.
3. **Generate.** Start from pure noise, guess the clean image, step to a slightly lower noise level, and repeat.

![One shoe under both noise schedules](results/adding_noise.png)
![The guess of the clean image during generation](results/denoising.png)

*Top: the same shoe under the two noise schedules. The linear one destroys it earlier. Bottom: the network's guess of the final image at different steps. The shape appears first and the details last.*

| Part | Choice made here |
|---|---|
| **Network** | U-Net, 28x28 to 7x7 and back, residual blocks, self-attention at 7x7, 511,265 parameters |
| **Conditions** | Noise level and class shift the features of every residual block. 10% of labels are dropped, for guidance |
| **Noise schedules** | Linear (Ho et al., 2020) and cosine (Nichol and Dhariwal, 2021), 1,000 levels |
| **Samplers** | DDPM and DDIM in one function, with any number of steps |
| **Training** | 8,000 steps of 64 images, Adam, warm-up then linear decay, moving average of the weights |

## Results

**The score.** FD is a Fréchet distance between 2,000 generated images and the training images, using 64 features of a small classifier trained on this dataset. Lower is better, and 2,000 real test images score 0.06. It uses the formula of the well-known FID with different features, so **these numbers cannot be compared with published FID values**. Two more measures help to explain it:

- *Label accuracy*: how often the classifier sees the class that was asked for. On real test images it is 92.8%.
- *Diversity*: how much the images of one class vary, where real images are 1. Above 1 is not good either, since it means variation that real clothes do not have.

### 1. Noise schedules and averaged weights

Two schedules, two training runs each, measured four times during training with DDIM and DDPM (50 steps).

![Score during training](results/schedules.png)

| After 8,000 steps | Cosine (2 runs) | Linear (2 runs) |
|---|---|---|
| Averaged weights, DDPM | **0.50 / 0.50** | 0.69 / 0.72 |
| Averaged weights, DDIM | 0.83 / 0.84 | 0.82 / 0.88 |
| Weights as trained, DDIM | 0.78 / 0.78 | 0.82 / 0.84 |

- **The winner depends on the sampler.** With DDPM the cosine schedule is ahead at every checkpoint in both runs. With DDIM the linear one is as good, and often slightly better in the middle of training. Comparing schedules with only one sampler would have given a half-true answer.
- **Averaging helps mostly while training is still noisy.** After 4,000 steps the averaged weights score between 1.6 and 2.0, while the raw weights jump between 2.3 and 5.2. At the end there is no gain. A likely reason is that the learning rate has fallen to zero by then, so the raw weights have already settled.
- **The error is not comparable between schedules.** The linear schedule has a lower error at every step `t` but not better images. Its high steps are almost pure noise, where guessing the noise is easy and teaches little.

![Error at each noise level](results/loss_by_time.png)

### 2. Samplers and number of steps

One model (cosine, averaged weights), different ways of generating.

![Score against number of steps](results/samplers.png)

| Steps | DDIM: FD | DDIM: diversity | DDPM: FD | DDPM: diversity | Seconds per 2,000 images (DDPM) |
|---|---|---|---|---|---|
| 5 | 3.19 | 1.00 | 2.64 | 0.72 | 4 |
| 10 | 1.56 | 1.07 | 1.39 | 0.83 | 6 |
| 20 | 1.05 | 1.11 | 0.81 | 0.90 | 11 |
| 50 | 0.92 | 1.12 | 0.48 | 0.98 | 30 |
| 100 | 0.92 | 1.12 | 0.46 | 1.00 | 61 |
| 250 | - | - | 0.44 | 0.98 | 156 |
| 1,000 | - | - | 0.46 | 1.00 | 626 |

- **50 steps are enough.** The differences between 50 and 1,000 DDPM steps are as small as the differences between two sets of random images (0.48 to 0.52 for the same model and settings), and 1,000 steps take 20 times longer.
- **Without guidance, DDPM beats DDIM at every tested number of steps.** This differs from the DDIM paper, which reports better quality than DDPM when steps are few. The pictures show why. Some DDIM images have harsh black and white speckles, which also explains the diversity above 1. A possible reason is that DDPM's fresh noise hides small errors of the network, while in DDIM they add up. A network this small makes more errors than the large ones in the papers.

![The same starting noise with both samplers](results/sampler_images.png)

### 3. Guidance

Guidance pushes the image towards its label. It costs a second network call per step.

![Score, label accuracy and diversity against guidance](results/guidance.png)

| Guidance | DDIM: FD | DDIM: label accuracy | DDIM: diversity | DDPM: FD | DDPM: label accuracy | DDPM: diversity |
|---|---|---|---|---|---|---|
| 1 (none) | 0.93 | 82.8% | 1.13 | 0.52 | 88.6% | 0.98 |
| 1.5 | 0.30 | 93.7% | 0.87 | **0.35** | 97.0% | 0.75 |
| 2 | **0.27** | 97.3% | 0.75 | 0.61 | 98.5% | 0.65 |
| 3 | 0.63 | 99.7% | 0.63 | 1.30 | 99.5% | 0.56 |
| 5 | 1.45 | 99.9% | 0.56 | 2.33 | 99.8% | 0.52 |

- **A little guidance is the cheapest improvement found here.** With DDIM it cuts the score from 0.93 to 0.27, better than any number of steps without guidance.
- **Label accuracy alone would mislead.** It keeps rising with stronger guidance, far above the 92.8% of real images, while the images become more alike and FD gets worse. The model starts to draw only the most typical shirt.
- **The best setting differs per sampler,** so it should be tuned for each one.

![Shirts from the same noise with stronger guidance](results/guidance_samples.png)

### 4. Can the quality score be trusted?

Automatic design methods, such as neural architecture search, may have to rank many models. Generating thousands of images for each is slow, so it is tempting to use few. This experiment ranks 16 models (4 training runs, saved at 4 moments) with small sets of images and compares the order with the one from 4,000 other images per model. Kendall's tau is 1 when the orders are identical and 0 when they are unrelated.

![Bias of the score and agreement of the rankings](results/score_reliability.png)

| Images per model | FD of the same model, mean (range) | Tau, all 16 models | Tau, 8 best trained |
|---|---|---|---|
| 100 | 2.23 (1.13 to 3.28) | 0.90 | 0.73 |
| 200 | 1.47 (0.92 to 1.99) | 0.93 | 0.84 |
| 500 | 1.18 (0.98 to 1.59) | 0.95 | 0.87 |
| 1,000 | 1.09 (0.95 to 1.30) | 0.97 | 0.91 |
| 2,000 | 1.03 | 0.98 | 0.93 |

- **The score is biased.** The same model looks twice as bad with 100 images as with 2,000. Scores measured with different numbers of images must never be compared.
- **Ranking is easier than measuring.** 100 images already sort good models from bad ones (tau 0.90), because the bias hits every model.
- **Close models need many images.** Among the 8 best trained models, 100 images give tau 0.73 on average and only 0.50 in the worst case. The 4 finished models score between 0.95 and 1.00 with 4,000 images, too close to call a winner. This is exactly the situation at the end of a search.
- **Correcting the bias does not improve the ranking.** The extrapolation of Chong and Forsyth (2020) brings the average score at 100 images from 2.23 to 1.15, close to the true value near 1. But it adds noise, and the ranking gets no better (tau 0.89 against 0.90 with 100 images, 0.93 against 0.98 with 2,000).

My [earlier project on architecture search](https://github.com/SadTaha05/evolutionary-nas-from-scratch) found the same pattern for image classifiers: cheap scores are fine for a rough selection and weakest among the best candidates.

### 5. Does it copy its training images?

For 1,000 generated images, the closest of the 60,000 training images was found. The same was done for 1,000 real test images, which cannot be copies.

![Distance to the nearest training image](results/copying.png)
![Generated images and their nearest training images](results/nearest_training_images.png)

Generated images are not closer to the training set (median distance 7.99) than real new images are (6.99), and the closest pair is at 3.55. There is no sign of copying. Distance between pixels is a simple test, though, and it can miss a copy that is shifted by a few pixels. The speckles of some DDIM images also increase the distance.

## Run it

Python 3.10 or newer. No GPU needed.

```bash
git clone https://github.com/SadTaha05/diffusion-from-scratch
cd diffusion-from-scratch
python -m venv .venv
.venv\Scripts\activate            # Windows; on Linux or macOS: source .venv/bin/activate
pip install -r requirements.txt

python -m pytest                                  # seconds
python -m scripts.generate --item Sandal          # draw 8 sandals with the included model, seconds
python -m scripts.generate --item "Ankle boot" --sampler ddim --guidance 3 --seed 7
```

To repeat the experiments:

```bash
python -m scripts.train_models    # 4 models, about 80 minutes on 4 cores
python -m scripts.evaluate        # all comparisons, roughly 3 hours (estimated)
python -m scripts.evaluate --fast # the same in about 1 hour, needs a C++ compiler
python -m scripts.figures         # tables and figures
```

The published numbers come from `--fast`, which compiles the network and uses 16-bit arithmetic. Pixels differ by about 0.01 on average (on a scale from -1 to 1) from the normal version.

## Code map

```
ddpm/diffusion.py        noise schedules, training loss, DDPM and DDIM, guidance
ddpm/unet.py             the network
ddpm/train.py            training loop and moving average
ddpm/metrics.py          classifier, Frechet distance and its extrapolation
ddpm/data.py             download and check Fashion-MNIST
scripts/generate.py      draw images with the trained model
scripts/train_models.py  train the four models
scripts/evaluate.py      every experiment on this page
scripts/figures.py       every table and figure on this page
tests/                   checks against cases with a known exact answer
docs/explained.md        the maths, linked to the code
results/                 trained model, raw numbers, figures
```

The samplers are tested on data where the perfect noise prediction has an exact formula. With that perfect predictor, both must return the original distribution, and they do. This separates errors in the sampler from errors of the network.

## How this fits with published research

| Finding here | Related work |
|---|---|
| Predicting the noise with a simple squared error works | [DDPM (Ho et al., NeurIPS 2020)](https://lacuna.tiptreesystems.com/work/denoising-diffusion-probabilistic-models/version/art_47d3f2e028cc4f018dbf9bf5c6560bcd) |
| The linear schedule wastes steps on almost pure noise | [Improved DDPM (Nichol and Dhariwal, ICML 2021)](https://lacuna.tiptreesystems.com/work/improved-denoising-diffusion-probabilistic-models-q2gn/version/art_f803157e9c5849c095d3b43b4e688a28) introduced the cosine schedule for this reason |
| Few steps can be enough | [DDIM (Song et al., ICLR 2021)](https://lacuna.tiptreesystems.com/work/denoising-diffusion-implicit-models/version/art_3970b0a9cb1a4f77851975d05168b3d8) samples 10 to 50 times faster than DDPM. Here DDPM stayed ahead at every step count without guidance, unlike in the paper |
| Guidance trades diversity for matching the label | [Classifier-free guidance (Ho and Salimans, 2022)](https://lacuna.tiptreesystems.com/work/classifier-free-diffusion-guidance/version/art_4802531e59484244a5a53933efab27d8) describes this trade-off |
| The score is biased with few images | [Chong and Forsyth, CVPR 2020](https://lacuna.tiptreesystems.com/work/effectively-unbiased-fid-and-inception-score-and-where-6zzm) showed this for FID and proposed the extrapolation tested here |
| FID itself has limits | [Jayasumana et al., CVPR 2024](https://lacuna.tiptreesystems.com/work/rethinking-fid-towards-a-better-evaluation-metric) question its assumptions and propose another score |
| Rankings need enough images | [Flexiffusion (Huang et al., CIKM 2025)](https://lacuna.tiptreesystems.com/work/flexiffusion-training-free-segment-wise-neural-architecture) searches efficient diffusion models with a cheaper score and recommends at least 1,000 images |

This project does not claim a new method. It rebuilds known ideas on a small scale, tests them openly, and reports where the results differ from the papers.

## Limits

- Fashion-MNIST images are small and grey. Results may be different on larger, coloured images.
- The models are small and trained for a short time (about 8.5 passes over the data). FD was still falling at the end, so longer training should help.
- Only two training runs per schedule. The sampler, guidance and copying experiments use a single model.
- The score depends on a small classifier that is itself wrong on 7% of real images.
- The sets of 100 to 1,000 images in experiment 4 are drawn from the same 2,000 images, so their repeats are not fully independent. The ranges are probably a little too narrow.
- The 16 models in experiment 4 are 4 runs at different moments, not 16 different architectures.

## How this was made

Built by Taha Sad as a study project with substantial AI assistance (Claude, by Anthropic) for the code, the experiments and this text. It is separate from my bachelor's thesis and contains no thesis results.
