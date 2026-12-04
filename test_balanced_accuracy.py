from evaluation import evaluate_classification

# recall 1/2, specificity 1/2 -> balanced accuracy 0.5
metrics = evaluate_classification([1, 1, 0, 0], [0.9, 0.1, 0.9, 0.1])
assert metrics["balanced_accuracy"] == 0.5

# Imbalanced data: always predicting the majority class is not rewarded
imbalanced = evaluate_classification([0] * 9 + [1], [0.1] * 10)
assert imbalanced["accuracy"] == 0.9
assert imbalanced["balanced_accuracy"] == 0.5

# Perfect predictions give 1.0
perfect = evaluate_classification([0, 1], [0.0, 1.0])
assert perfect["balanced_accuracy"] == 1.0

print("Balanced accuracy test passed!")
