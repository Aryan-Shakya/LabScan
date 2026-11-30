# Experiment 3: Create an Entangled Two-Qubit Bell State

import numpy as np

I = np.eye(2)

H = (1 / np.sqrt(2)) * np.array([
    [1, 1],
    [1, -1]
])

CNOT = np.array([
    [1, 0, 0, 0],
    [0, 1, 0, 0],
    [0, 0, 0, 1],
    [0, 0, 1, 0]
])

state = np.array([1, 0, 0, 0])

H_first = np.kron(H, I)
state = H_first @ state
state = CNOT @ state

print("Bell State:")
print(state)

probabilities = abs(state) ** 2
basis = ["|00>", "|01>", "|10>", "|11>"]

print("\nProbabilities:")
for i in range(4):
    print(basis[i], "=", probabilities[i])

# Algorithm:
# 1. Start.
# 2. Import the NumPy library.
# 3. Define the identity, Hadamard, and CNOT matrices.
# 4. Initialize the two-qubit state to |00>.
# 5. Use the Kronecker product to apply H to the first qubit.
# 6. Apply the CNOT gate to the resulting state.
# 7. Calculate the probabilities of the four basis states.
# 8. Display the Bell state and its probabilities.
# 9. Stop.
