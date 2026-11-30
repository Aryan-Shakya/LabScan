# Experiment 8: Implement a Quantum Machine-Learning Model for Image Classification

import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from qiskit.circuit.library import ZZFeatureMap, RealAmplitudes
from qiskit_machine_learning.algorithms import VQC
from qiskit_machine_learning.optimizers import COBYLA
from qiskit.primitives import StatevectorSampler


mnist = fetch_openml(
    "mnist_784",
    version=1,
    as_frame=False,
    parser="auto"
)

X = mnist.data
y = mnist.target.astype(int)

mask = (y == 0) | (y == 1)
X = X[mask]
y = y[mask]

pca = PCA(n_components=4)
X_reduced = pca.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_reduced,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

scaler = MinMaxScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

num_qubits = X_train.shape[1]

feature_map = ZZFeatureMap(
    feature_dimension=num_qubits,
    reps=2,
    entanglement="linear"
)

ansatz = RealAmplitudes(
    num_qubits=num_qubits,
    reps=2,
    entanglement="linear"
)

optimizer = COBYLA(maxiter=50)
sampler = StatevectorSampler()

vqc = VQC(
    sampler=sampler,
    feature_map=feature_map,
    ansatz=ansatz,
    optimizer=optimizer
)

train_size = 200
test_size = 50

X_train_small = X_train[:train_size]
y_train_small = y_train[:train_size]
X_test_small = X_test[:test_size]
y_test_small = y_test[:test_size]

vqc.fit(X_train_small, y_train_small)
y_pred = vqc.predict(X_test_small)

accuracy = accuracy_score(y_test_small, y_pred)
confusion = confusion_matrix(y_test_small, y_pred)

print("Quantum Image Classifier Accuracy:", accuracy)
print("Classification Report:")
print(classification_report(y_test_small, y_pred))
print("Confusion Matrix:")
print(confusion)

# Algorithm:
# 1. Start.
# 2. Import the required dataset, preprocessing, evaluation, and Qiskit tools.
# 3. Load the MNIST handwritten-digit dataset.
# 4. Select images labelled 0 or 1.
# 5. Reduce the image features to four dimensions using PCA.
# 6. Split the data into training and testing sets.
# 7. Scale the training and testing features using MinMaxScaler.
# 8. Create a ZZFeatureMap and a RealAmplitudes ansatz.
# 9. Create a VQC using the COBYLA optimizer and StatevectorSampler.
# 10. Train the VQC using the training samples.
# 11. Predict the labels of the testing samples.
# 12. Calculate and display accuracy, classification report, and confusion matrix.
# 13. Stop.
