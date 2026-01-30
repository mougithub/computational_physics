# SVD-based least squares solving

import numpy as np
import matplotlib.pyplot as plt

def least_squares_svd(x, y):
    x = np.asarray(x)
    y = np.asarray(y)

    # Design matrix
    # X = [1  x]
    X = np.column_stack((np.ones(len(x)), x))

    # SVD of X
    # X = U * Sigma * V^T
    U, S, VT = np.linalg.svd(X, full_matrices=False)
    
    # Invert singular values
    Sigma_inv = np.diag(1 / S)

    # Build pseudoinverse
    # X^+ = V * Sigma^{-1} * U^T
    X_pinv = VT.T @ Sigma_inv @ U.T

    # Solve for parameters
    # theta = X^+ y
    theta = X_pinv @ y
    
    a0 = theta[0]
    a1 = theta[1]

    # Compute fitted y values

    y_fit = X @ theta
    return a0, a1, y_fit

# Example

x = np.array([1, 2, 3, 4])
y = np.array([2, 3, 5, 4])

a0, a1, y_fit = least_squares_svd(x, y)

print(f"a0 (intercept) = {a0:.4f}")
print(f"a1 (slope)     = {a1:.4f}")

# Smooth line for plotting
x_line = np.linspace(x.min() - 1, x.max() + 1, 100)
y_line = a0 + a1 * x_line

# Plot
plt.scatter(x, y, color ="Red", label="Data points")
plt.plot(x_line, y_line, label="SVD least-squares fit")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()