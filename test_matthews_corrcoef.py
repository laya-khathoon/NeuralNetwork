from evaluation import evaluate_classification

# Perfect predictions -> +1
assert evaluate_classification([0, 1, 0, 1], [0.0, 1.0, 0.0, 1.0])["matthews_corrcoef"] == 1.0

# Every prediction flipped -> -1
assert evaluate_classification([0, 1, 0, 1], [1.0, 0.0, 1.0, 0.0])["matthews_corrcoef"] == -1.0

# Same chance of being right either way -> 0
assert evaluate_classification([1, 1, 0, 0], [0.9, 0.1, 0.9, 0.1])["matthews_corrcoef"] == 0.0

# A row or column of the confusion matrix is empty: defined as 0.0, no divide by zero
assert evaluate_classification([0, 1], [0.9, 0.9])["matthews_corrcoef"] == 0.0

# Imbalanced data: predicting only the majority class gets no credit
assert evaluate_classification([0] * 9 + [1], [0.1] * 10)["matthews_corrcoef"] == 0.0

print("Matthews correlation test passed!")
