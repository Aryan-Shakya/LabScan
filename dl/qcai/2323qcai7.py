# Experiment 7: Implement a Quantum Kernel-Based Classifier

import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from qiskit.circuit.library import ZZFeatureMap
from qiskit_machine_learning.kernels import FidelityQuantumKernel


X, y = make_classification(
    n_samples=200,
    n_features=2,
    n_classes=2,
    n_informative=2,
    n_redundant=0,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

num_features = X_train.shape[1]

feature_map = ZZFeatureMap(
    feature_dimension=num_features,
    reps=2,
    entanglement="linear"
)

quantum_kernel = FidelityQuantumKernel(feature_map=feature_map)

K_train = quantum_kernel.evaluate(x_vec=X_train)
K_test = quantum_kernel.evaluate(x_vec=X_test, y_vec=X_train)

model = SVC(kernel="precomputed", C=1.0)
model.fit(K_train, y_train)

y_pred = model.predict(K_test)

accuracy = accuracy_score(y_test, y_pred)
confusion = confusion_matrix(y_test, y_pred)

print("Quantum Kernel Classifier Accuracy:", accuracy)
print("Classification Report:")
print(classification_report(y_test, y_pred))
print("Confusion Matrix:")
print(confusion)

# Algorithm:
# 1. Start.
# 2. Import the required data, scaling, classifier, and quantum-kernel tools.
# 3. Generate a two-class dataset with two features.
# 4. Split the dataset into training and testing sets.
# 5. Scale the training and testing features.
# 6. Create a ZZFeatureMap to encode the data.
# 7. Create the FidelityQuantumKernel.
# 8. Calculate the training and testing kernel matrices.
# 9. Train an SVC using the training kernel matrix.
# 10. Predict the classes of the testing samples.
# 11. Calculate and display accuracy, classification report, and confusion matrix.
# 12. Stop.
