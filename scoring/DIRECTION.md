# Research Direction

## Research Problem
This benchmark concerns passive two-point-source superresolution: estimating source separation below the point-spread-function scale from direct intensity images when nuisance source parameters (coherence, brightness balance, phase, photon budget) and practical image corruptions (photon noise, background brightening, photon loss, misalignment) are unknown.

## Core Objective
Improve the accuracy of per-image separation estimates, especially deep below the diffraction scale and under heavy corruption, without requiring test-time knowledge or control of nuisance source properties, and without losing accuracy on any subgroup of source properties.

## Approach Scope
Work should remain within optical superresolution for passive two-source images. It is in scope to improve the physics used to build training targets, the learning system, the training data you generate with the provided model, the inference procedure, calibration, and robustness strategies.

## Out of Bounds
Switching to a different problem formulation, using active-source control, using external labelled datasets, relying on known nuisance parameters or experiment membership at test time, or using more than the stated training-image budget for a comparable submission.
