# MNIST GAN (Concise Overview)

Minimal GAN that learns to generate MNIST digits using lightweight MLPs.

## Architecture
- Generator (G): `z ∈ R^100 → 32 → 64 → 128 → 784` with LeakyReLU(0.2) between layers and `tanh` on output. The `784` dims reshape to `1×28×28`.
- Discriminator (D): `784 → 128 → 64 → 32 → 1` with LeakyReLU(0.2); outputs a logit for real/fake.
- Regularization: small `Dropout(0.3)` in both G and D.
- Loss: `BCEWithLogitsLoss` (so D outputs raw logits, not probabilities).

## How It Works
- Preprocess: MNIST tensors are scaled from `[0,1]` to `[-1,1]` to match G’s `tanh` output.
- D step (per batch):
  - Real: `D(x_real)` vs target `1` → real loss.
  - Fake: sample `z ~ N(0, I)`, make `x_fake = G(z)`, then `D(x_fake.detach())` vs target `0` → fake loss.
  - Optimize D on `real_loss + fake_loss`.
- G step: sample new `z`, compute `x_fake = G(z)`, then train G with `D(x_fake)` vs target `1` (G tries to fool D).

## Key Hyperparams
- Latent size: `z=100`; batch size: `64`; epochs: `500` (tune as needed).
- Optimizer: Adam `lr=2e-4` for both G and D (default betas).
- DataLoader: shuffled, `num_workers=4`, `pin_memory=True`.

## Tricks That Make It Work
- Match data range to `tanh` (`[-1,1]`) for stable gradients.
- Use `LeakyReLU(0.2)` to avoid dying ReLUs in both nets.
- Train D on detached fakes to prevent gradients leaking into G during D update.
- Track both `D` and `G` losses to catch collapse/overpowering early.
- Light dropout as noise/regularization to stabilize early training.
- Optional (if needed): one‑sided label smoothing for real labels, or slightly more D steps per G step.

## Results
Loss curves during training:

![Loss Curves](loss.png)

Generated digits (samples):

![Generated Digits](generated_digits.png)
