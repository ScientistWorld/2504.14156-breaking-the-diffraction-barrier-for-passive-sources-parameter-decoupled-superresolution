# Paper's Method

How the paper approaches the problem, i.e. the paper's core contributions.

## Key Contribution

The paper introduces a parameter-decoupled superresolution protocol for passive two-point sources. Ratios of same-parity Hermite-Gaussian mode probabilities cancel the unknown coherence, brightness imbalance, phase, and photon statistics, leaving a separation-only quantity.

## Approach

The source is modeled as a two-state Gaussian-PSF density matrix with separation `s`, coherence magnitude `|gamma|`, balance `b`, and phase `phi`. Projecting onto HG modes gives `p_q = exp(-Q) Q^q/q! * B_q/N(Q)`, where `Q=s^2/(16 sigma^2)`. For same-parity modes, the nuisance-dependent terms cancel in `r_mn=p_m/p_n`, and for modes 2 and 0 the separation is recovered by `s=4 sigma (2 r_20)^(1/4)`.

The machine-learning component is a physics-informed CNN trained on synthetic two-source images with randomized nuisance parameters, random orientation, centroid shift, brightness noise, and photon loss. The network has convolutional layers with average pooling and six sigmoid outputs representing HG-ratio-derived targets for the first six modes.

## Main Claims

Primary claim: the integrated HG-ratio/CNN method estimates sub-diffraction separations robustly without prior knowledge of passive-source nuisance parameters.

Secondary claims: the method remains robust to background brightness corruption, photon loss, centroid shifts, and orientation mismatch; experimental Mach-Zehnder and SLM data support the same trend.
