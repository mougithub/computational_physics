# Ridge Regression as Damped Oscillator

# Regularization in machine learning is mathematically identical to the mathematical effect of damping in physics!
# Ridge adds λI to stabilize ill-conditioned systems, just like damping stabilizes resonant oscillators.

# - Damping stabilizes vibration
# - ridge stabilizes estimation
# Both stabilize the system by adding a penalty term

import numpy as np
import matplotlib.pyplot as plt

# Creating a resonance problem

# Generate synthetic "modes"
np.random.seed(0)
t = np.linspace(0, 10, 200)

# Nearly resonant modes
phi1 = np.sin(t)
phi2 = np.sin(t + 0.001)   # almost identical -> resonance

# Design matrix
X = np.column_stack([phi1, phi2])

# True signal amplitudes
a_true = np.array([1.0, -1.0])

# Create signal: y = 1.0·phi1 - 1.0·phi2 + noise
y = X @ a_true + 0.3 * np.random.randn(len(t))


# Measurements with noise

# Undamped solution (least squares)
# solving (XᵀX) a = Xᵀy
# Like a perfect spring with NO friction
a_ls = np.linalg.inv(X.T @ X) @ X.T @ y  

# The physical problem:** When `phi1` and `phi2` are nearly identical (resonant), the matrix `XᵀX` becomes nearly **singular** (almost non-invertible).
# This is like:
# XᵀX ≈ [100   99.5]
#       [99.5  100 ]
# columns are almost identical! Taking the inverse amplifies tiny errors massively, leading to unstable amplitude estimates.


#  So we go for Ridge Regression solution (Like adding Damping)
#  what we will be solving: 
#(XᵀX + λI) a = Xᵀy
# - `λI` is the **regularization term**
# - At resonance (modes nearly identical), without λ, amplitudes → ∞
# - With λ > 0, amplitudes stay finite

# The analogy:** The term `λI` acts **exactly like damping in a physical oscillator!**

# m ẍ + γ ẋ + k x = F(t)
# - `γ ẋ` is the **damping term** (friction)
# - At resonance (ω ≈ ω₀), without damping, amplitude → ∞
# - With damping, amplitude stays finite

lam = 10.0   # damping strength
a_ridge = np.linalg.inv(X.T @ X + lam * np.eye(2)) @ X.T @ y

# -----------------------------
# Predictions
# -----------------------------
y_ls = X @ a_ls
y_ridge = X @ a_ridge

# -----------------------------
# Plot
# -----------------------------
plt.figure(figsize=(8,5))
plt.plot(t, y, 'k.', alpha=0.3, label="Noisy data")
plt.plot(t, y_ls, 'r--', label="Undamped (Least Squares)")
plt.plot(t, y_ridge, 'b', label="Damped (Ridge)")
plt.legend()
plt.xlabel("t")
plt.ylabel("x(t)")
plt.title("Ridge regression = damping resonant modes")
plt.grid(True)
plt.show()

print("True amplitudes:     ", a_true)
print("Undamped solution:   ", a_ls)
print("Damped (ridge):      ", a_ridge)
