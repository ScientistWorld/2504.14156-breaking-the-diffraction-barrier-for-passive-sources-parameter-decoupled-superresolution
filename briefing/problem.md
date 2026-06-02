# Problem Definition

What problem does this paper address? Write this so that someone with no knowledge of the paper can understand what needs to be solved and how success is measured.

Do NOT describe the paper's method or solution here — only the problem itself. Think about if a future scientist agent try to solve this problem from scratch without knowing what approach the paper took. If you leak the solution, you compromise the benchmark.

## Research Question

Estimate the sub-diffraction separation between two passive point sources from blurred intensity images when the source properties are not controlled or known. The task is difficult because the observed image can vary with coherence, relative brightness, phase, photon statistics, background corruption, photon loss, centroid shifts, and orientation changes.

## Why It Matters

Reliable separation estimation below the optical diffraction scale would enable passive superresolution in settings where active manipulation is infeasible, including distant-source imaging, fragile biological samples, and precision metrology.

## Success Criteria

A successful system predicts the true separation in units of the point-spread-function width with high normalized fidelity, remains useful below the conventional resolution limit, and does not rely on knowing nuisance source parameters at test time.
