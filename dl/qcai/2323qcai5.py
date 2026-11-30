# Experiment 5: Implement QFT and Inverse QFT Using Python

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator


def qft(circuit, n):
    for i in range(n):
        circuit.h(i)
        for j in range(i + 1, n):
            circuit.cp(np.pi / (2 ** (j - i)), j, i)
    return circuit


def iqft(circuit, n):
    for i in reversed(range(n)):
        for j in reversed(range(i + 1, n)):
            circuit.cp(-np.pi / (2 ** (j - i)), j, i)
        circuit.h(i)
    return circuit


n = 3
simulator = AerSimulator()

qc_qft = QuantumCircuit(n, n)
qc_qft.x(0)
qft(qc_qft, n)
qc_qft.measure(range(n), range(n))

compiled_qft = transpile(qc_qft, simulator)
result_qft = simulator.run(compiled_qft, shots=1024).result()
counts_qft = result_qft.get_counts()

print("QFT Circuit:")
print(qc_qft)
print("QFT measurement counts:", counts_qft)

qc_iqft = QuantumCircuit(n, n)
qc_iqft.x(0)
qft(qc_iqft, n)
iqft(qc_iqft, n)
qc_iqft.measure(range(n), range(n))

compiled_iqft = transpile(qc_iqft, simulator)
result_iqft = simulator.run(compiled_iqft, shots=1024).result()
counts_iqft = result_iqft.get_counts()

print("\nQFT followed by inverse QFT circuit:")
print(qc_iqft)
print("Measurement counts after QFT and inverse QFT:", counts_iqft)

# Algorithm:
# 1. Start.
# 2. Import NumPy, quantum circuit, transpiler, and simulator tools.
# 3. Define the QFT using Hadamard and controlled-phase gates.
# 4. Define the inverse QFT using negative phase angles and reverse gate order.
# 5. Create a three-qubit circuit and prepare the initial state.
# 6. Apply QFT, measure the qubits, and run the simulator for 1024 shots.
# 7. Display the QFT circuit and measurement counts.
# 8. Create another three-qubit circuit and prepare the same initial state.
# 9. Apply QFT followed by inverse QFT, then measure the qubits.
# 10. Run the simulator and display the circuit and measurement counts.
# 11. Stop.
