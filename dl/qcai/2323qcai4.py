# Experiment 4: Implement the Deutsch-Jozsa Algorithm

from qiskit import QuantumCircuit, transpile
from qiskit_aer import AerSimulator

def deutsch_jozsa(n, function_type="balanced"):
    qc = QuantumCircuit(n + 1, n)

    qc.x(n)

    for qubit in range(n + 1):
        qc.h(qubit)

    if function_type == "constant":
        pass
    elif function_type == "balanced":
        for qubit in range(n):
            qc.cx(qubit, n)
    else:
        raise ValueError("function_type must be 'constant' or 'balanced'")

    for qubit in range(n):
        qc.h(qubit)

    for qubit in range(n):
        qc.measure(qubit, qubit)

    simulator = AerSimulator()
    compiled_circuit = transpile(qc, simulator)
    result = simulator.run(compiled_circuit, shots=1024).result()
    counts = result.get_counts()

    if "0" * n in counts:
        classification = "CONSTANT"
    else:
        classification = "BALANCED"

    return qc, classification, counts


n = 3

for function_type in ["constant", "balanced"]:
    circuit, classification, counts = deutsch_jozsa(
        n,
        function_type=function_type
    )

    print(f"\nFunction type tested: {function_type}")
    print("Measurement results:", counts)
    print("Function is:", classification)
    print(circuit.draw())

# Algorithm:
# 1. Start.
# 2. Import the required Qiskit and simulator tools.
# 3. Create n input qubits and one ancilla qubit.
# 4. Apply X to the ancilla and H to all qubits.
# 5. Apply the oracle for the constant or balanced function.
# 6. Apply H to each input qubit.
# 7. Measure the input qubits.
# 8. Run the circuit on the simulator for 1024 shots.
# 9. If the result contains all zeros, classify the function as constant.
# 10. Otherwise, classify the function as balanced.
# 11. Display the circuit, measurement results, and classification.
# 12. Stop.
