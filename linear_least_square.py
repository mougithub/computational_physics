"""
Linear Least Squares Regression Model: y = a0 + a1*x
"""
"""
    Computes least-squares fit for y = a0 + a1*x
    Returns
    -------
    a0 : float (intercept)
    a1 : float (slope)
    y_fit : ndarray (fitted y values) """

import numpy as np
import matplotlib.pyplot as plt


def linear_least_squares(x, y):
   
    x = np.asarray(x)
    y = np.asarray(y)

    n = len(x)

    sx = np.sum(x)
    sy = np.sum(y)
    sx2 = np.sum(x**2)
    sxy = np.sum(x*y)

    denom = (sx**2 - n*sx2)

    a0 = (sx*sxy - sx2*sy) / denom
    a1 = (sx*sy - n*sxy) / denom

    y_fit = a0 + a1*x

    return a0, a1, y_fit


def plot_fit(x, y, a0, a1):
    
    x_line = np.linspace(min(x)-1, max(x)+1, 100)
    y_line = a0 + a1*x_line

    plt.scatter(x, y, color="red", label="Data")
    plt.plot(x_line, y_line, label="Least Squares Fit")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True)
    plt.show()


# Example 
if __name__ == "__main__":
    x = [1, 2, 3, 4]
    y = [2, 3, 5, 4]

    a0, a1, y_fit = linear_least_squares(x, y)

    print(f"Intercept (a0): {a0:.4f}")
    print(f"Slope (a1): {a1:.4f}")

    plot_fit(x, y, a0, a1)
