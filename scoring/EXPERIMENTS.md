# Experiment Overview

All three experiments are scored on one shuffled pool of images (12,000 on the hidden test, 6,000 in the dev pool). A method sees only the images; which experiment an image belongs to is not revealed, and the scores are split by experiment afterwards. Every image carries photon noise at an unknown photon budget, random pixel corruption, unknown orientation and a small centroid shift. Separations are spread evenly per decade between 0.02 and 1 sigma.

## synthetic_full_parameter_uncertainty (weight 0.5)
The central question: can the separation of two passive sources be estimated when everything about the sources that changes the image (coherence, relative brightness, relative phase) is unknown and varies from image to image? Half of each pool. Besides the overall and headline (s >= 0.06 sigma) fidelity, it measures the deep sub-diffraction regime (s < 0.1 sigma), tail errors, and whether accuracy holds across the coherence x brightness-balance subgroups, i.e. that the estimate does not depend on the unknown source properties. A method must beat the direct-imaging baseline on this experiment's headline fidelity, or the whole run counts as failed.

## synthetic_ideal_source (weight 0.2)
The same task when the sources happen to be ideal (incoherent and equally bright), recorded under the same acquisition conditions, so a method cannot tell these images apart by how they were taken. It checks that robustness to unknown source properties is not paid for with accuracy in the simplest case. A quarter of each pool.

## synthetic_noise_robustness (weight 0.3)
The full-uncertainty task under heavy source-independent corruption: each image has background brightening or photon loss on 200 to 1,400 of its 1,444 pixels. It tests whether the estimate stays useful when most pixels are corrupted, including a slice with 1,000 or more corrupted pixels. A quarter of each pool.
