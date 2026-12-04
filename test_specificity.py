import numpy as np

from evaluation import evaluate_classification

# 3 negatives: 2 predicted negative, 1 predicted positive -> specificity 2/3
metrics = evaluate_classification([0, 0, 0, 1], [0.1, 0.2, 0.9, 0.9])
assert abs(metrics["specificity"] - 2 / 3) < 1e-9

# No negatives in the data: specificity falls back to 0.0, not a crash
only_positive = evaluate_classification([1, 1], [0.9, 0.8])
assert only_positive["specificity"] == 0.0

# Perfect predictions give specificity 1.0
perfect = evaluate_classification([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])
assert perfect["specificity"] == 1.0

print("Specificity test passed!")
