# Experiment 1: Qubit States and Superposition Using the Hadamard Gate

from qiskit import QuantumCircuit
from qiskit.quantum_info import Statevector

qc0 = QuantumCircuit(1)
qc0.h(0)

print("Circuit for |0> followed by H:")
print(qc0)

state0 = Statevector.from_instruction(qc0)
print("Final state:", state0)
print("Probabilities:", state0.probabilities_dict())

qc1 = QuantumCircuit(1)
qc1.x(0)
qc1.h(0)

print("\nCircuit for |1> followed by H:")
print(qc1)

state1 = Statevector.from_instruction(qc1)
print("Final state:", state1)
print("Probabilities:", state1.probabilities_dict())

# Algorithm:
# 1. Start.
# 2. Import QuantumCircuit and Statevector.
# 3. Create a one-qubit circuit initialized to |0>.
# 4. Apply the Hadamard gate to the qubit.
# 5. Calculate and display the final state and probabilities.
# 6. Create another one-qubit circuit initialized to |0>.
# 7. Apply the X gate followed by the Hadamard gate.
# 8. Calculate and display the final state and probabilities.
# 9. Stop.
