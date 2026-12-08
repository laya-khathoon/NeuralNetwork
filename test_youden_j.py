from evaluation import evaluate_classification

# Perfect predictions -> J = 1
perfect = evaluate_classification([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])
assert perfect["youden_j"] == 1.0

# Always wrong -> J = -1
wrong = evaluate_classification([0, 1, 0, 1], [1.0, 0.0, 1.0, 0.0])
assert wrong["youden_j"] == -1.0

# Predicting one class for everything -> J = 0 (no better than chance)
always_one = evaluate_classification([0, 1, 0, 1], [0.9, 0.9, 0.9, 0.9])
assert always_one["youden_j"] == 0.0

# It is the balanced accuracy rescaled to run from -1 to 1
metrics = evaluate_classification([0, 0, 0, 1, 1], [0.1, 0.2, 0.9, 0.8, 0.4])
assert abs(metrics["youden_j"] - (2 * metrics["balanced_accuracy"] - 1)) < 1e-9

print("Youden J test passed!")
