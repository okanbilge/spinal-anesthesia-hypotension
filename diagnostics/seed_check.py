"""Rerun the primary analysis (mode 0, syndecan-1 set, nine models) with another seed.

Usage: python diagnostics/seed_check.py SEED   (results in results/seed_SEED/main)
"""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import hypotension_pipeline as hp  # noqa: E402

seed = int(sys.argv[1])
hp.RANDOM_STATE = seed
hp.RESULTS_ROOT = os.path.join(ROOT, "results", f"seed_{seed}")
clf = hp.HypotensionClassifier("main")
for model_id in clf.MODELS_CONFIG:
    for fold in range(1, clf.n_folds + 1):
        clf.run_call(model_id, True, fold, 0)
clf.aggregate()
