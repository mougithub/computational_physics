from sklearn.linear_model import LinearRegression
import numpy as np
import matplotlib.pyplot as plt
x = np.array([1, 2, 3, 4]).reshape(-1, 1)
y = np.array([2, 3, 5, 4])

model = LinearRegression(fit_intercept=True)
model.fit(x, y)

a1 = model.coef_[0]
a0 = model.intercept_

print(f"a0 (intercept) = {a0:.4f}")
print(f"a1 (slope)     = {a1:.4f}")

# Generate smooth line for plotting
x_line = np.linspace(x.min() - 1, x.max() + 1, 100).reshape(-1, 1)
y_line = model.predict(x_line)

# Plot
plt.scatter(x, y, color="red", label="Data points")
plt.plot(x_line, y_line, label="Linear regression fit by sklearn")
plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.grid(True)
plt.show()