from evaluation import evaluate_classification

# tn=1, fn=1 -> NPV 0.5
metrics = evaluate_classification([1, 1, 0, 0], [0.9, 0.1, 0.9, 0.1])
assert metrics["negative_predictive_value"] == 0.5

# Perfect predictions give 1.0
perfect = evaluate_classification([0, 1], [0.0, 1.0])
assert perfect["negative_predictive_value"] == 1.0

# No negative predictions at all: NPV falls back to 0.0, not a crash
no_negatives = evaluate_classification([0, 1], [0.9, 0.9])
assert no_negatives["negative_predictive_value"] == 0.0

# Every negative prediction is wrong
all_wrong = evaluate_classification([1, 1], [0.1, 0.1])
assert all_wrong["negative_predictive_value"] == 0.0

print("Negative predictive value test passed!")
