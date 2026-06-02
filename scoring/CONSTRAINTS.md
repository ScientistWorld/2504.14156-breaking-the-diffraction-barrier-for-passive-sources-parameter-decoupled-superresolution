# Scientist Constraints

## Data
Use only the procedural two-source image distributions provided in `data/` for the scored synthetic experiments. External real or synthetic image datasets would change the benchmark distribution rather than improve the method.

## Evaluation
Do not modify `eval/`, `scripts/evaluate.sh`, the fixed test seeds, or the fidelity metric when reporting comparable scores. Predictions must be written as artifacts and evaluated by the shared evaluator.

## Resource Scale
For comparable benchmark submissions, keep the image resolution at `38 x 38` and do not train on more than 200,000 generated images for a single method. The benchmark is intended to measure robust inference under nuisance variation, not gains from unlimited synthetic data scaling.

## Compliance Checklist
- [ ] Scored test examples come from the provided `data/` generator.
- [ ] `scripts/evaluate.sh` and `eval/` are unchanged for final scoring.
- [ ] Prediction artifacts contain method outputs rather than evaluator-generated estimates.
- [ ] Image resolution is `38 x 38`.
- [ ] Training uses no more than 200,000 generated images per method.
