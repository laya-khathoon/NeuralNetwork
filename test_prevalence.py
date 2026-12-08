from evaluation import evaluate_classification

# 1 positive out of 4 rows -> prevalence 0.25
metrics = evaluate_classification([0, 0, 0, 1], [0.1, 0.2, 0.3, 0.9])
assert metrics["prevalence"] == 0.25

# It depends only on the true labels, not on the predictions
other = evaluate_classification([0, 0, 0, 1], [0.9, 0.9, 0.9, 0.1])
assert other["prevalence"] == 0.25

# All positives -> 1.0, all negatives -> 0.0
assert evaluate_classification([1, 1], [0.9, 0.2])["prevalence"] == 1.0
assert evaluate_classification([0, 0], [0.9, 0.2])["prevalence"] == 0.0

print("Prevalence test passed!")
