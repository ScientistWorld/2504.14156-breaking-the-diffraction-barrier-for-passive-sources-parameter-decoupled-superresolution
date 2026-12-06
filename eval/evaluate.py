#!/usr/bin/env python3
"""Single-method scorer behind scripts/evaluate.sh (dev pool, same rules as the train slice).

    python -m eval.evaluate --method-name NAME --predictions checkpoints/NAME_predictions.npz \
        --scores scoring/scores.json
"""

from __future__ import annotations

from eval.train.evaluate import main

if __name__ == "__main__":
    main()
