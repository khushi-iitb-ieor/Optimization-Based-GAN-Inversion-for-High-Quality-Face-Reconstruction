# Optimization-Based GAN Inversion for Face Reconstruction Using a DCGAN

A from-scratch **DCGAN** trained on **CelebA** (64×64), plus an **optimization-based GAN inversion** pipeline that recovers a latent code `z` for a real, unseen face photograph by gradient descent through the frozen generator.

> Summer Research Internship project, Motilal Nehru National Institute of Technology Allahabad (MNNIT)
> **Author:** Khushi Gupta, M.Sc. Operations Research, IIT Bombay
> **Guide:** Dr. Dushyant Kumar Singh, Dept. of Computer Science Engineering, MNNIT Allahabad

---

## Overview

GAN inversion asks: given a trained generator `G` and a real image `x`, find

```
z* = argmin_z || G(z) - x ||²
```

This project:

1. Implements and trains a DCGAN (generator + spectrally-normalized discriminator) on CelebA.
2. Inverts the trained generator on **10 unseen face photographs** by optimizing a random `z ∈ R^100`.
3. Evaluates reconstructions with **MSE, PSNR and SSIM**, plus error maps, latent-space diagnostics, a random-restart experiment, and an ablation over step budget and loss function. The 10-image evaluation is run **twice with independent random seeds** to show run-to-run variability.

<p align="center">
  <img src="assets/fig_samples.png" width="35%" alt="DCGAN samples"/>
  <img src="assets/fig_recon.png" width="50%" alt="Original vs reconstruction"/>
</p>
<p align="center"><em>Left: unconditional DCGAN samples (epoch 25). Right: original target vs. inversion after 5000 steps.</em></p>

---

## Architecture

**Generator** (`z ∈ R^100×1×1` → `3×64×64`): 5 transposed-conv stages, BatchNorm + ReLU, final Tanh. The generator used for inversion has base width 64 (channels 1024 → 512 → 256 → 128).

| Layer | Output shape |
|---|---|
| Block 1 | (1024, 4, 4) |
| Block 2 | (512, 8, 8) |
| Block 3 | (256, 16, 16) |
| Block 4 | (128, 32, 32) |
| Output | (3, 64, 64) |

**Discriminator**: strided convolutions with **spectral normalization**, BatchNorm, LeakyReLU(0.2), Sigmoid output.

**Training stabilization**: spectral norm on every discriminator conv and label smoothing (real = 0.9, fake = 0.1).

> **Note:** a DCGAN-style `N(0, 0.02²)` init function is defined in the training notebook, but it is called directly on the model instead of via `model.apply(...)`, so it has no effect and PyTorch's default init was used. Switching to `gen.apply(initialize_weights)` is a one-line fix.

### Training configuration

| Hyperparameter | Value |
|---|---|
| Latent dim | 100 |
| Image size | 64 × 64 |
| Batch size | 128 |
| Generator / Discriminator LR | 2e-4 / 1e-4 |
| Optimizer | Adam (β1 = 0.5, β2 = 0.999) |
| Loss | BCE with label smoothing |
| Epochs used for inversion | 25 (`checkpoint_epoch_25.pth`) |
| Hardware | NVIDIA Tesla T4 (Kaggle) |

---

## Inversion Method

```python
z = torch.randn(1, Z_DIM, 1, 1, device=device, requires_grad=True)
optimizer = torch.optim.Adam([z], lr=0.01)
criterion = torch.nn.MSELoss()

for step in range(num_steps):
    optimizer.zero_grad()
    loss = criterion(gen(z), real_image)   # generator weights are frozen
    loss.backward()
    optimizer.step()
```

| Experiment | Setting |
|---|---|
| Single-image demo | 5000 steps, lr = 0.01, MSE |
| Multi-image evaluation, Run A | 10 images, 1000 steps, MSE, seeds 100–109 |
| Multi-image evaluation, Run B | 10 images, 1000 steps, MSE, seeds 1000–1009 |
| Random-restart robustness | 5 restarts, same target |
| Ablation | steps {500, 1000, 3000, 5000} × loss {MSE, L1, Smooth L1}, on `face01`–`face03` |

---

## Results

### Multi-image evaluation (10 unseen images, 1000 steps, MSE loss)

Inversion starts from a random `z`, so the evaluation was run twice with independent seeds.

| Metric | Run A mean (std) | Run B mean (std) |
|---|---|---|
| MSE | 0.0125 (0.0076) | 0.0138 (0.0085) |
| PSNR (dB) | 19.75 (2.62) | 19.31 (2.66) |
| SSIM | **0.539** (0.118) | **0.510** (0.104) |
| SSIM range (min – max) | 0.301 – 0.727 | 0.379 – 0.659 |
| Runtime (s/image) | 3.99 | n/a |

Both runs agree on the **best three** targets (`face04`, `face09`, `face02`) and on the **worst** (`face01`). Individual images can still shift by up to about 0.13 SSIM between runs (e.g. `face03`: 0.528 vs 0.399), which reflects the non-convex landscape described below.

<p align="center">
  <img src="assets/fig_grid.png" width="95%" alt="Reconstruction grid (Run A)"/>
</p>
<p align="center"><em>Run A. Top: original images. Bottom: DCGAN reconstructions.</em></p>

<p align="center">
  <img src="assets/fig_box.png" width="95%" alt="Metric distribution (Run B)"/>
</p>
<p align="center"><em>Run B metric distributions.</em></p>

**Best / worst reconstructions (Run B, by SSIM)**

| | Image | SSIM | PSNR (dB) | MSE |
|---|---|---|---|---|
| Best | face04 | 0.659 | 19.61 | 0.0109 |
| | face09 | 0.639 | 23.51 | 0.0045 |
| | face02 | 0.620 | 22.09 | 0.0062 |
| Worst | face08 | 0.429 | 16.89 | 0.0205 |
| | face03 | 0.399 | 20.50 | 0.0089 |
| | face01 | 0.379 | 17.17 | 0.0192 |

Brighter targets reconstruct better in this sample (correlation between mean brightness and SSIM = 0.81; contrast = −0.13), but with n = 10 this is exploratory only.

### Single-image demo (5000 steps)

- Loss reduced from 1.0333 to 0.0371 (**96.4 %** relative reduction)
- MSE 0.009287, PSNR 20.32 dB, SSIM 0.5768
- Mean absolute pixel error 0.0648; error concentrates on hair, eyes and background

<p align="center">
  <img src="assets/fig_loss.png" width="80%" alt="Loss curve"/>
</p>
<p align="center">
  <img src="assets/fig_error.png" width="80%" alt="Error map"/>
</p>
<p align="center">
  <img src="assets/fig_progress.png" width="90%" alt="Reconstruction progress"/>
</p>

### Latent-space diagnostics

- Optimized latent norm `‖z*‖ = 13.44` vs. expected `√100 = 10` (drifts from the prior, since `z` is unregularized).
- Linear interpolation between `z*` and a random latent gives smooth, plausible morphs, so the latent space is locally smooth.

<p align="center">
  <img src="assets/fig_interp.png" width="90%" alt="Latent interpolation"/>
</p>

### Random-restart robustness (5 restarts, same target)

Mean MSE 0.01158, mean PSNR 19.39 dB, mean SSIM 0.495. Optimized latents end up about as far apart (avg. pairwise distance 14.48) as random `N(0, I)` vectors (13.85), which is direct evidence of a **non-convex** inversion landscape.

### Ablation: step budget × loss function

| Best configuration | Mean SSIM | Mean PSNR | Mean MSE | Time / image |
|---|---|---|---|---|
| **Smooth L1, 5000 steps** | 0.6345 | 22.67 dB | 0.00605 | 18.81 s |

Runtime scales approximately linearly with step count (about 5 ms/step, about 200 steps/s on a T4).

<p align="center">
  <img src="assets/fig_ablation.png" width="95%" alt="Ablation study"/>
</p>

---

## Key Takeaways

- A lightly trained 64×64 DCGAN reconstructs coarse pose, lighting and skin tone, but loses identity-specific detail (hairstyle, expression, fine geometry). Mean SSIM is about 0.51 to 0.54 across two independent runs.
- Poor reconstructions are attributable to the **difficulty of inversion and limited generator capacity**, not a broken latent space.
- Smooth L1 with a larger step budget gives a modest but consistent improvement over raw MSE.
- Results vary from run to run because of random initialization, so single-run numbers should be read as samples of a stochastic procedure.

## Limitations

- Generator trained for only 25 epochs at 64×64.
- Pixel-wise losses only (no perceptual loss / LPIPS).
- Default PyTorch weight init (the DCGAN init routine did not take effect).
- Unregularized latent optimization.
- Small test set (10 images); ablation run on three images.
- No encoder-based (amortized) inversion baseline.

## Future Work

- Hybrid pixel + perceptual (VGG / LPIPS) loss
- Latent-norm regularization toward the `N(0, I)` prior
- Encoder-based inversion baseline
- Multi-restart best-of-N selection with the best loss/step config
- Longer training / higher resolution, and a larger evaluation set

---

## Tech Stack

PyTorch · Torchvision · scikit-image (PSNR, SSIM) · scikit-learn (PCA) · pandas · matplotlib · Kaggle (Tesla T4)
