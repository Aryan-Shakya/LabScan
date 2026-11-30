# Experiment 2: Implement and Analyze Fundamental Quantum Gates Using NumPy

import numpy as np

I = np.array([[1, 0], [0, 1]])
X = np.array([[0, 1], [1, 0]])
Y = np.array([[0, -1j], [1j, 0]])
Z = np.array([[1, 0], [0, -1]])
H = (1 / np.sqrt(2)) * np.array([[1, 1], [1, -1]])

zero = np.array([1, 0])
one = np.array([0, 1])

print("X|0> =", X @ zero)
print("Y|0> =", Y @ zero)
print("Z|0> =", Z @ zero)
print("H|0> =", H @ zero)

state = H @ zero
probability_0 = abs(state[0]) ** 2
probability_1 = abs(state[1]) ** 2

print("Quantum state:", state)
print("Probability of |0> =", probability_0)
print("Probability of |1> =", probability_1)

print("X² = I:", np.allclose(X @ X, I))
print("Y² = I:", np.allclose(Y @ Y, I))
print("Z² = I:", np.allclose(Z @ Z, I))
print("H² = I:", np.allclose(H @ H, I))

results = np.random.choice(
    [0, 1],
    size=1000,
    p=[probability_0, probability_1]
)

print("Number of 0 results:", np.sum(results == 0))
print("Number of 1 results:", np.sum(results == 1))

# Algorithm:
# 1. Start.
# 2. Import the NumPy library.
# 3. Define the I, X, Y, Z, and H gate matrices.
# 4. Define the basis states |0> and |1>.
# 5. Apply the X, Y, Z, and H gates to |0>.
# 6. Calculate the measurement probabilities after applying H to |0>.
# 7. Verify that applying X, Y, Z, and H twice gives the identity matrix.
# 8. Simulate 1000 measurement outcomes using the calculated probabilities.
# 9. Count and display the number of 0 and 1 outcomes.
# 10. Stop.
