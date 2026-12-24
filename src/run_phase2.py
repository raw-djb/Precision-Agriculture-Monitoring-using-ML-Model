"""Run Phase 2 in order:  python src/run_phase2.py"""
import exploratory
import make_targets
import preprocess
import temporal_features
import validate

for step in (preprocess, make_targets, temporal_features, exploratory, validate):
    print("running", step.__name__, flush=True)
    step.run()
