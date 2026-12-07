from evaluation import evaluate_classification

# 3 negatives: 1 predicted positive -> false positive rate 1/3
metrics = evaluate_classification([0, 0, 0, 1], [0.1, 0.2, 0.9, 0.9])
assert abs(metrics["false_positive_rate"] - 1 / 3) < 1e-9

# It is the complement of specificity whenever negatives exist
assert abs(metrics["false_positive_rate"] + metrics["specificity"] - 1.0) < 1e-9

# No negatives in the data: falls back to 0.0, not a crash
only_positive = evaluate_classification([1, 1], [0.9, 0.8])
assert only_positive["false_positive_rate"] == 0.0

# Perfect predictions give 0.0
perfect = evaluate_classification([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])
assert perfect["false_positive_rate"] == 0.0

print("False positive rate test passed!")
