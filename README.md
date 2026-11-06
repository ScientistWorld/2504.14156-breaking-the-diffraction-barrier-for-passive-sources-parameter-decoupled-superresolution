# Breaking the Diffraction Barrier for Passive Sources: Parameter-Decoupled Superresolution Assisted by Physics-Informed Machine Learning

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2504.14156"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2504.14156-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2504.14156](https://arxiv.org/abs/2504.14156) |
|:---|:---|
| **Domain** | Computational imaging / optical superresolution |
| **TL;DR** | The paper estimates passive two-source separations below the diffraction scale by combining nuisance-canceling Hermite-Gaussian mode ratios with a physics-informed CNN. |

## Summary

The paper addresses superresolution for passive two-point sources whose coherence, brightness balance, phase, and photon statistics are unknown. Its theory shows that ratios of same-parity HG mode probabilities depend only on separation, avoiding a multi-parameter estimation problem. A CNN trained on synthetic physics images learns these ratio-derived quantities while tolerating practical image corruption and misalignment. Reported synthetic and experimental tests show useful fidelity at separations more than an order of magnitude below the diffraction scale.

## Problem

Estimate the sub-diffraction separation between two passive point sources from blurred intensity images when the source properties are not controlled or known. The task is difficult because the observed image can vary with coherence, relative brightness, phase, photon statistics, background corruption, photon loss, centroid shifts, and orientation changes.

## The paper's method

The paper introduces a parameter-decoupled superresolution protocol for passive two-point sources. Ratios of same-parity Hermite-Gaussian mode probabilities cancel the unknown coherence, brightness imbalance, phase, and photon statistics, leaving a separation-only quantity.

## Key results of the paper

- Synthetic full-parameter uncertainty: fidelity above 0.82 for separations at or above `0.06 sigma`.
- Noise and photon-loss robustness: about 0.90 fidelity at `0.1 sigma` under substantial pixel corruption.
- Experimental SLM setting with partial coherence and imbalance: fidelity above 0.82 for separations around `0.075 sigma`.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.6-sol-xhigh` | +144.4 |
| `gpt-5.6-luna-xhigh` | +63.8 |
| `gpt-5.6-terra-xhigh` | -9.2 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2504.14156 --mode innovate --agent claude-code
sw evaluate 2504.14156
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

