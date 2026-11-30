# Experiment 6: Construct and Optimize a Parameterized Quantum Circuit

import cirq
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import minimize


qubit = cirq.GridQubit(0, 0)


def get_expectation(angle):
    circuit = cirq.Circuit(cirq.rx(angle).on(qubit))
    simulator = cirq.Simulator()
    result = simulator.simulate(circuit)
    state_vector = result.final_state_vector

    probability_0 = abs(state_vector[0]) ** 2
    probability_1 = abs(state_vector[1]) ** 2

    return probability_0 - probability_1


def cost_function(params):
    return get_expectation(params[0])


initial_guess = [np.random.uniform(0, 2 * np.pi)]
angle_history = [initial_guess[0]]
loss_history = [cost_function(initial_guess)]


def callback(params):
    angle_history.append(params[0])
    loss_history.append(cost_function(params))


result = minimize(
    cost_function,
    initial_guess,
    method="COBYLA",
    callback=callback
)

print("Optimized angle:", result.x[0])
print("Final minimum cost:", result.fun)
print("Expected optimal angle:", np.pi)

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(loss_history)
axes[0].set_title("Cost Function History")
axes[0].set_xlabel("Optimization Step")
axes[0].set_ylabel("Cost")

axes[1].plot(angle_history)
axes[1].set_title("Optimized Angle History")
axes[1].set_xlabel("Optimization Step")
axes[1].set_ylabel("Angle (radians)")

plt.tight_layout()
plt.show()

# Algorithm:
# 1. Start.
# 2. Import Cirq, NumPy, Matplotlib, and the SciPy optimizer.
# 3. Initialize a single qubit.
# 4. Create an RX circuit using a parameter angle.
# 5. Simulate the circuit and calculate the expectation value.
# 6. Define the cost function using the expectation value.
# 7. Select a random initial angle.
# 8. Use COBYLA to optimize the angle and minimize the cost.
# 9. Display the optimized angle and final cost.
# 10. Plot the cost and angle histories.
# 11. Stop.
