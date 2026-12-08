from evaluation import evaluate_classification

# 3 predicted positives, 1 of them wrong -> false discovery rate 1/3
metrics = evaluate_classification([1, 1, 0, 0], [0.9, 0.8, 0.7, 0.1])
assert abs(metrics["false_discovery_rate"] - 1 / 3) < 1e-9

# Complement of precision whenever something was predicted positive
assert abs(metrics["false_discovery_rate"] + metrics["precision"] - 1.0) < 1e-9

# Nothing predicted positive: falls back to 0.0, not a crash
none_predicted = evaluate_classification([1, 0], [0.1, 0.2])
assert none_predicted["false_discovery_rate"] == 0.0

# Perfect predictions give 0.0
perfect = evaluate_classification([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])
assert perfect["false_discovery_rate"] == 0.0

print("False discovery rate test passed!")
