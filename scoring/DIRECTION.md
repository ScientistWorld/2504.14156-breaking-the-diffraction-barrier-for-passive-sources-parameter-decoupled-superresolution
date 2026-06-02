# Research Direction

## Research Problem
This benchmark concerns passive two-point-source superresolution: estimating source separation below the point-spread-function scale when nuisance source parameters and practical image corruptions are unknown.

## Core Contribution
The research direction is parameter-decoupled separation inference for passive sources. Improvements should preserve the central idea that nuisance source properties should not need to be estimated explicitly at test time.

## Approach Scope
Work should remain within physics-informed optical superresolution for passive two-source images. It is in scope to improve the image model, the HG-ratio target parameterization, the neural architecture, the loss, augmentation schedules, or the way ratio information is extracted from images.

## Out of Bounds
Switching to a different problem formulation, using active-source control, using external labels from experimental datasets not included here, or replacing the task with generic image regression that ignores the parameter-decoupling premise is out of bounds.
