# Neural Network from Scratch

A feedforward neural network implemented from scratch using Python and NumPy, without TensorFlow or PyTorch. This educational project demonstrates neural network fundamentals and binary classification on both a logical dataset and a real-world dataset.

**Live demo:** [Neural Network Studio](https://neural-network-studio.vercel.app/) - the static web build in `web/`, hosted on Vercel.

**Streamlit version:** [neuralnetwork-l4tpqwmfgvw2sgamrfhmu9.streamlit.app](https://neuralnetwork-l4tpqwmfgvw2sgamrfhmu9.streamlit.app/) - the same playground as a Python app.

## Neural Network Studio (web app)

`app.py` is a complete interactive playground built with Streamlit:

- **Built-in datasets:** OR Logic, XOR Logic, and scikit-learn's breast cancer dataset, or upload your own CSV.
- **Configurable architecture:** choose the number of hidden layers and neurons per layer; hidden layers use ReLU, the output layer uses sigmoid.
- **Training controls:** epochs, learning rate, test-split fraction and random seed, with a live progress indicator.
- **Results:** accuracy, precision, recall and F1 on the held-out test set, a confusion matrix, and the training-loss curve.
- **Inspection tools:** a network architecture diagram, a layer inspector (neurons, activation, weight and bias counts), a prediction explorer for individual test samples, and a dataset preview with CSV export.

### Architecture view

![Neural Network Studio - architecture view](screenshots/nn-architecture.jpg)

### Training results on the breast cancer dataset

![Neural Network Studio - training results](screenshots/nn-training.jpg)

The run shown above uses the app's configuration (30-16-8-1 layers, 300 epochs, learning rate 0.01) and reached F1 0.979 on 114 held-out samples. Results vary with the chosen architecture and hyperparameters; the command-line script `train_real_dataset.py` (below) reports its own recorded metrics.

Run it locally:

```powershell
python -m pip install -r requirements.txt
streamlit run app.py
```

## Features

- **Activation functions:** Sigmoid, ReLU, and their derivatives.
- **Dense layers:** Weight and bias initialization, forward propagation, and backpropagation.
- **Loss function:** Binary cross-entropy.
- **Training:** Gradient descent with epoch-by-epoch loss history.
- **Prediction:** Probability estimates and binary class predictions with a configurable threshold.
- **Evaluation:** Accuracy, precision, recall, F1 score, and confusion-matrix counts.
- **Visualization:** Training-loss graphs using Matplotlib.
- **Real dataset:** Training and evaluation using scikit-learn's breast cancer dataset.
- **Web app:** Interactive Streamlit interface (see above).
- **Tests:** Individual test scripts for the main components.

## Technologies

- Python
- NumPy
- Matplotlib
- scikit-learn
- Streamlit
- pytest

### Pinned versions

`requirements.txt` pins the exact versions the recorded runs used (NumPy 2.3.5,
Matplotlib 3.10.9, scikit-learn 1.7.2, pandas 2.3.3, Streamlit 1.65.0,
pytest 9.2.0). Install from that file rather than a global Python so the
screenshots and the numbers above match what you see.

## Project Structure

```text
NeuralNetwork/
├── app.py                    # Streamlit web app (Neural Network Studio)
├── activations.py
├── layers.py
├── losses.py
├── model.py                  # NeuralNetwork class, with summary() for architecture/parameter counts
├── ARCHITECTURE.md           # How forward, backward and the update flow through the layers
├── predictor.py
├── evaluation.py
├── visualization.py
├── demo_training_plot.py
├── train_real_dataset.py
├── test_activations.py
├── test_activation_stability.py
├── test_layers.py
├── test_dense_gradients.py
├── test_losses.py
├── test_loss_boundaries.py
├── test_training.py
├── test_training_history.py
├── test_evaluation.py
├── test_metric_boundaries.py
├── test_visualization.py
├── test_predictor.py
├── test_model_summary.py
├── screenshots/              # App screenshots used in this README
├── requirements.txt
├── README.md
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/laya-khathoon/NeuralNetwork.git
cd NeuralNetwork
```

Create and activate a virtual environment on Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Run the Project

### 1. Train on the OR logic dataset

```powershell
python test_training.py
```

The script demonstrates learning the OR function using four binary input combinations.

### 2. Train on a real dataset

```powershell
python train_real_dataset.py
```

This script loads the breast cancer dataset from scikit-learn, splits it into training and test sets, standardizes the features, trains the neural network, reports classification metrics, and saves a training-loss graph as `real_dataset_training_loss.png`.

The dataset contains 569 samples and 30 features. The experiment is for educational purposes and is not intended for clinical diagnosis.

Latest recorded run: accuracy 0.965, precision 0.972, recall 0.972, F1 score 0.972 on the held-out test split (70 true positives, 40 true negatives, 2 false positives, 2 false negatives).

### 3. Generate a training-loss plot

```powershell
python demo_training_plot.py
```

The graph is saved as `training_loss.png`.

### 4. Launch the web app

```powershell
streamlit run app.py
```

## Prediction API

Use the `predict` function from `predictor.py` with a trained network and inputs that have the same feature order and preprocessing used during training:

```python
from predictor import predict

# network must already be trained.
# X must contain preprocessed input features.
probabilities, predicted_classes = predict(
    network,
    X,
    threshold=0.5
)

print(probabilities)
print(predicted_classes)
```

The function returns probabilities and binary predictions. A probability greater than or equal to the threshold is classified as class 1; otherwise, it is classified as class 0.

## Evaluation Metrics

The `evaluation.py` module calculates:

- Accuracy
- Precision
- Recall
- F1 score
- Specificity (true negative rate; also callable on its own as
  `specificity_score(y_true, y_pred)`)
- False positive rate and false negative rate (the complements of specificity and recall)
- Balanced accuracy (average of recall and specificity)
- Youden's J (recall + specificity - 1; 0 means no better than chance)
- False discovery rate (the complement of precision)
- Prevalence (the share of rows whose true label is 1)
- Negative predictive value (how often a predicted 0 is right; also
  callable on its own as `negative_predictive_value(y_true, y_pred)`)
- Matthews correlation coefficient (-1 to 1, fair on imbalanced data; also
  callable on its own as `matthews_corrcoef(y_true, y_pred)`)
- Brier score (`brier_score`; mean squared error of the probabilities, 0 is
  perfect and 0.25 is what always answering 0.5 gives on a balanced set)
- ROC AUC (`roc_auc_score`; 1 is a perfect ranking, 0.5 is a coin flip, and
  tied scores share their average rank, so it works on imbalanced data)
- Expected calibration error (`expected_calibration_error`; the weighted gap
  between stated confidence and observed accuracy, 0 is perfectly calibrated)
- Cohen's kappa (`cohens_kappa`; agreement with the chance level taken out, 1
  is perfect, 0 is chance and a negative value is worse than chance)
- True positives, true negatives, false positives, and false negatives
- Confusion-matrix counts on their own (`confusion_matrix_counts(y_true,
  y_pred)`; the same four numbers, for when the matrix is all you want)

Two more functions help pick the threshold instead of accepting 0.5:

- `threshold_sweep(y_true, y_prob, thresholds=None)` returns one row per
  threshold from 0.1 to 0.9 (or a list you give) with precision, recall, F1 and
  how many positives were predicted, lowest threshold first.
- `best_threshold(y_true, y_prob, metric="f1_score")` returns the threshold
  that scores best on precision, recall or F1. When several thresholds tie it
  returns the middle of the winning run, which leaves the most room on either
  side for new data.

The ROC AUC and the calibration error need a positive and a negative label to
be defined, so a single-class set reports the threshold metrics only.

The meaning of the positive class depends on how the dataset encodes its target labels.

## Testing

The suite is 192 tests across 62 files. Run all of it:

```powershell
python -m pytest -q
```

Run one file while you work on it:

```powershell
python -m pytest test_predictor.py -v
```

Every test file also runs on its own, for example `python test_layers.py`. The
tests need no dataset and no network: they build small arrays and check shapes,
gradients, loss values and metric edge cases.

## Troubleshooting

- **`Activate.ps1 cannot be loaded` in PowerShell.** Run
  `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass` in that window,
  then activate the virtual environment again.
- **`ModuleNotFoundError: No module named 'numpy'`.** The virtual environment is
  not active. Activate it first, then install from `requirements.txt`.
- **`python` opens the Microsoft Store.** Use `py` instead, for example
  `py -m pytest -q`.
- **Port 8501 already in use.** Another Streamlit app is running; close it, or
  start this one with `streamlit run app.py --server.port 8502`.
- **Training looks flat.** The OR and XOR datasets are tiny. Give the network more
  epochs, or lower the learning rate, before assuming the code is wrong.

## Example OR Dataset

| Input | Expected output |
|---|---:|
| `[0, 0]` | 0 |
| `[0, 1]` | 1 |
| `[1, 0]` | 1 |
| `[1, 1]` | 1 |

In the recorded training run, the loss decreased from approximately 0.992725 to 0.004776, and all four inputs were classified correctly at a threshold of 0.5.

## Learning Objectives

- Understand forward propagation and backpropagation.
- Implement activation and loss functions.
- Learn how gradients update model parameters.
- Track training loss and evaluate predictions.
- Apply a from-scratch model to a real dataset.

## Future Improvements

- Add multiclass classification.
