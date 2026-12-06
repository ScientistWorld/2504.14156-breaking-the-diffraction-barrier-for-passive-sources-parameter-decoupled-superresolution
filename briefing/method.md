# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces a parameter-decoupled superresolution protocol for passive two-point sources. Ratios of same-parity Hermite-Gaussian mode probabilities cancel the unknown coherence, brightness imbalance, phase, and photon statistics, leaving a separation-only quantity.

## Approach

The source is modeled as a two-state Gaussian-PSF density matrix with separation `s`, coherence magnitude `|gamma|`, balance `b`, and phase `phi`. Projecting onto HG modes gives `p_q = exp(-Q) Q^q/q! * B_q/N(Q)`, where `Q=s^2/(16 sigma^2)`, `B_q = b + 1 + (-1)^q k` and `k = 2|gamma| sqrt(b) cos(phi)`. For same-parity modes, the nuisance-dependent terms cancel in `r_mn=p_m/p_n`, and for modes 2 and 0 the separation is recovered by `s=4 sigma (2 r_20)^(1/4)`.

The machine-learning component is a physics-informed CNN trained on 200,000 synthetic 38 x 38 two-source images (7 epochs) with randomized nuisance parameters, random orientation, centroid shift, background brightening, and photon loss. The network has convolutional layers with average pooling and six sigmoid outputs for the first six HG modes; the separation is read out from the decoupled ratio of modes 2 and 0.

## Implementation in this gym (`method/`)

- The six sigmoid outputs are trained on the Eq. 5 mode probabilities `p_0..p_5` of each training image (each through a fixed invertible per-mode transform so that sub-diffraction values are resolvable), with binary cross-entropy against the targets.
- The separation is decoded from `p_2 / p_0` with Eq. 7.
- Training corruption covers the levels the paper tests: 30% of the training images use the generator's heavy corruption mode (one corruption type at 200 to 1,400 pixels), the rest its standard mode.
- The layer sizes, optimizer (Adam, learning rate 1e-3, batch 256), sub-diffraction loss weighting, and checkpoint selection on a held-out generated validation set are filled in; the paper does not specify them.

## Main Claims

Primary claim: the integrated HG-ratio/CNN method estimates sub-diffraction separations robustly without prior knowledge of passive-source nuisance parameters.

Secondary claims: the method remains robust to background brightness corruption, photon loss, centroid shifts, and orientation mismatch; experimental Mach-Zehnder and SLM data support the same trend.
