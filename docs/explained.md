# How diffusion works, from the formulas to the code

Each section gives the idea, the formula, and the place in the code.

## 1. Adding noise

Take a clean image `x0` and add a little Gaussian noise, 1,000 times. At the end nothing of the image is left. One step is

$$x_t = \sqrt{1-\beta_t}\,x_{t-1} + \sqrt{\beta_t}\,\varepsilon, \qquad \varepsilon \sim \mathcal N(0, I)$$

The image is shrunk a little before noise is added, so that the total variance stays near 1 instead of growing.

A sum of Gaussians is again Gaussian, so all the steps up to `t` can be done in one jump. With $\alpha_t = 1-\beta_t$ and $\bar\alpha_t = \alpha_1 \alpha_2 \cdots \alpha_t$:

$$x_t = \sqrt{\bar\alpha_t}\,x_0 + \sqrt{1-\bar\alpha_t}\,\varepsilon$$

$\bar\alpha_t$ says how much of the image is left: 1 is clean, 0 is pure noise. This jump is what makes training practical, because any step can be trained without computing the steps before it.

Code: `Diffusion.add_noise` in [`ddpm/diffusion.py`](../ddpm/diffusion.py).

## 2. Two noise schedules

The schedule decides how fast $\bar\alpha_t$ falls.

- **Linear** (Ho et al., 2020): $\beta_t$ grows in a straight line from 0.0001 to 0.02.
- **Cosine** (Nichol and Dhariwal, 2021): $\bar\alpha_t$ follows a squared cosine, so the image disappears more gradually. The authors saw that on small images the linear schedule wastes many of its last steps on images that are already almost pure noise.

Code: `linear_betas` and `cosine_betas`.

## 3. What the network learns

The network sees the noisy image, the step `t` and the class label. It guesses the noise that was added:

$$L = \mathbb E_{x_0,\,t,\,\varepsilon}\;\big\|\varepsilon - \varepsilon_\theta(x_t, t, \text{label})\big\|^2$$

This is ordinary mean squared error. There is no second network to fight against, as in a GAN, which is one reason why training is stable.

Knowing the noise is the same as knowing the clean image, because the jump formula can be turned around:

$$\hat x_0 = \frac{x_t - \sqrt{1-\bar\alpha_t}\;\varepsilon_\theta}{\sqrt{\bar\alpha_t}}$$

At a high noise level this guess is a blurry average of everything the image could be. That is why one single step is not enough to make a good image.

Code: `Diffusion.loss`.

## 4. The network

A U-Net shrinks the image from 28x28 to 7x7 and grows it back. The low resolution sees the whole shape and the high resolution keeps the details. Skip connections carry the details across.

- `t` becomes a vector of sines and cosines, then goes through a small MLP. The label is an embedding. Their sum shifts the features inside every residual block, so one network can handle all 1,000 noise levels and all 10 classes.
- Self-attention is used only at 7x7 (49 positions). Its cost grows with the square of the number of positions, so at 28x28 it would compute 256 times more pairs.
- The last layer of every block starts at zero, so each block begins as (almost) the identity. This makes the start of training calm.

Code: [`ddpm/unet.py`](../ddpm/unet.py), 511,265 parameters.

## 5. Generating: DDPM and DDIM

Start from pure noise. Repeat: guess the clean image, then move to a slightly lower noise level. Both samplers fit in one formula. To go from step `t` to an earlier step `s`:

$$x_s = \sqrt{\bar\alpha_s}\,\hat x_0 + \sqrt{1-\bar\alpha_s-\sigma^2}\;\varepsilon_\theta + \sigma z, \qquad z \sim \mathcal N(0, I)$$

$$\sigma = \eta\,\sqrt{\frac{1-\bar\alpha_s}{1-\bar\alpha_t}}\;\sqrt{1-\frac{\bar\alpha_t}{\bar\alpha_s}}$$

- $\eta = 1$ is **DDPM**: every step adds fresh noise.
- $\eta = 0$ is **DDIM** (Song et al., 2021): no new noise. The same starting noise always gives the same image, and steps can be skipped with much less damage.

The training is the same for both. The choice is made only when generating.

In the code the guessed clean image is also limited to [-1, 1], the valid range of pixels. Early guesses can be far outside it.

Code: `Diffusion.sample`. The parameter `eta` is $\eta$ and `count` is the number of steps.

## 6. Classifier-free guidance

During training, 10% of the labels are replaced by a special "no label" class. One network therefore learns two things: how a sandal looks, and how clothes look in general. When generating, both guesses are combined:

$$\varepsilon = \varepsilon_{\text{no label}} + g\,(\varepsilon_{\text{label}} - \varepsilon_{\text{no label}})$$

- $g = 0$ ignores the label, and $g = 1$ is the plain conditional model.
- $g > 1$ exaggerates what makes the label special. Images match the label better but become more alike.
- The price is two network calls per step.

Code: `Diffusion.predict_noise`.

## 7. Averaging the weights

The weights jump around during training, because every batch is different. A second copy moves slowly towards them:

$$\theta_{\text{avg}} \leftarrow 0.999\,\theta_{\text{avg}} + 0.001\,\theta$$

This is an exponential moving average over roughly the last 1,000 steps. It is used for generating, never for training.

Code: `update_average` in [`ddpm/train.py`](../ddpm/train.py).

## 8. Measuring quality

One cannot compare a generated image with "the right answer", because there is none. Instead, a large set of generated images is compared with a large set of real ones:

1. A classifier turns every image into 64 numbers (features).
2. Each set is summarised by its mean $\mu$ and covariance $\Sigma$.
3. The Fréchet distance compares the two summaries:

$$\text{FD} = \|\mu_1-\mu_2\|^2 + \operatorname{tr}\!\big(\Sigma_1+\Sigma_2-2(\Sigma_1\Sigma_2)^{1/2}\big)$$

The mean notices wrong content. The covariance notices missing variety. The well-known FID is the same formula with features of an ImageNet network. Here the features come from a small Fashion-MNIST classifier, so **these numbers cannot be compared with published FID values**.

The score has a weakness. A covariance estimated from few images is inaccurate, and this makes the distance too large on average. The error shrinks like $1/n$, so Chong and Forsyth (2020) measure the score at several `n`, fit a line against $1/n$, and read its value at $1/n = 0$.

Code: `frechet_distance` and `extrapolated_distance` in [`ddpm/metrics.py`](../ddpm/metrics.py).

## 9. How the code is checked

Generated pictures can look fine even when a formula is wrong. The tests use a case where the answer is known. If the "images" are single Gaussian numbers, the best possible noise prediction has an exact formula. With that perfect predictor, both samplers must return the original mean and standard deviation, and they do. The same file compares the DDPM noise with the formula of the paper, and the Fréchet distance with a hand-made example.

Code: [`tests/test_diffusion.py`](../tests/test_diffusion.py).
