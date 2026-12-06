# Verification Report

> Historical (iteration 9). The scores below predate the iteration-11 hardening, which rebuilt the test (photon noise, pooled hidden test) and retrained the reference; current numbers and evidence are in `HARDENING.md`.

## Initial Assessment
The workspace claimed `core_claim`. During verification I found an unrun, stale follow-up change that had diverged the code and milestone bookkeeping from the already validated score artifacts; I reverted that change and rechecked the restored reproduction. After restoration, the claimed milestone is justified: `scores.json` reports `fidelity_s_ge_006 = 0.8161` on the full source-parameter uncertainty benchmark, close to the paper's reported 0.82 and above the direct-imaging baseline.

## Issues Found
- Minor: `scripts/evaluate.sh` had a stale comment describing the wrong `scores.json` schema.
- Minor: `scripts/run.sh` refreshed existing ignored prediction artifacts rather than exercising the end-to-end reproduction path from source.
- Minor: `validate.py --compare` warns that train/test evaluators regenerate fixed labels from seeds. I reviewed the design: those evaluators still read method prediction artifacts and do not import or rerun `method/`, so this is a heuristic warning rather than a blocking issue.

## Fixes Applied
- Reverted the stale unrun code change so the checked-in method matches the validated `core_claim` run.
- Corrected the `scripts/evaluate.sh` output-contract comment to match the actual `experiments -> results -> method -> metrics` schema.
- Updated `scripts/run.sh` to call `scripts/reproduce.sh`, then refresh train/test scores and run validation.
- Removed generated root `__pycache__` files from the workspace.
- Re-ran `python validate.py --compare`; all checks passed.

## Final Judgment
The workspace is ready to serve as a research gym for the reproduced scope. The problem/evaluation documents are method-agnostic, `eval/` and `data/` do not import from `method/`, scoring uses scientific quantities rather than reproduction-error metrics or wall-clock time, and the train/test scoring artifacts enumerate the same methods. The main limitation is scientific scope: this is a synthetic-data core-claim reproduction, not the paper's laboratory MZ/SLM validation or stronger secondary robustness results.

- Milestone: core_claim
- Ready for gym use: yes
- Confidence: medium
- Key limitation: synthetic data only; secondary and laboratory results are not reproduced.
