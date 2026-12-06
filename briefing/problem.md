# Problem Definition

## Research Question

Estimate the sub-diffraction separation between two passive point sources from blurred intensity images when the source properties are not controlled or known. The task is difficult because the observed image can vary with coherence, relative brightness, phase, photon statistics, background corruption, photon loss, centroid shifts, and orientation changes.

## Setting in this gym

Images are 38 x 38 pixels covering +-3 sigma, where sigma is the point-spread-function width. Separations range from 0.02 to 1 sigma, with equal weight per decade, so most of the difficulty sits well below the diffraction scale. Each image is recorded with photon (shot) noise at an unknown photon budget, random pixel brightening and dimming, and 8-bit quantization. The source model, camera model and a generator for labelled training images are in `data/two_source.py`.

## Why It Matters

Reliable separation estimation below the optical diffraction scale would enable passive superresolution in settings where active manipulation is infeasible, including distant-source imaging, fragile biological samples, and precision metrology.

## Success Criteria

A successful system predicts the true separation in units of the point-spread-function width with high normalized fidelity, remains useful below the conventional resolution limit, and does not rely on knowing nuisance source parameters at test time.
