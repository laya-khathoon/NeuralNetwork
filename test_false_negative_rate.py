from evaluation import evaluate_classification

# 4 positives: 1 predicted negative -> false negative rate 1/4
metrics = evaluate_classification([1, 1, 1, 1, 0], [0.9, 0.8, 0.7, 0.2, 0.1])
assert abs(metrics["false_negative_rate"] - 0.25) < 1e-9

# It is the complement of recall whenever positives exist
assert abs(metrics["false_negative_rate"] + metrics["recall"] - 1.0) < 1e-9

# No positives in the data: falls back to 0.0, not a crash
only_negative = evaluate_classification([0, 0], [0.1, 0.2])
assert only_negative["false_negative_rate"] == 0.0

# Perfect predictions give 0.0
perfect = evaluate_classification([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])
assert perfect["false_negative_rate"] == 0.0

print("False negative rate test passed!")
