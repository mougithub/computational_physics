""" Numerical Newton–Raphson method with a finite-difference derivative """

def f_value(f, x):
    return f(x)

# forward finite difference
def forward_derivative(f, x, h=1e-5):
    return (f_value(f, x + h) - f_value(f, x)) / h

def newton_forward(f, x0, max_iter=100):
    x = x0
    for _ in range(max_iter):
        df = forward_derivative(f, x)
        if abs(df) < 1e-12:
            raise ValueError("Derivative too small, method unstable")
        x = x - f_value(f, x) / df
    return round(x, 2)  # similar to original

# central finite difference
def central_derivative(f, x, h=1e-5):
    return (f_value(f, x + h) - f_value(f, x - h)) / (2*h)

def newton_central(f, x0, tol=1e-6, max_iter=100):
    x = x0
    for _ in range(max_iter):
        df = central_derivative(f, x)
        if abs(df) < 1e-12:
            raise ValueError("Derivative too small, method unstable")
        x_new = x - f_value(f, x) / df
        if abs(f_value(f, x_new)) < tol:
            return x_new  # full precision, stops early if close enough
        x = x_new
    return x  # last iterate if tolerance not reached

#example
def f(x):
    return x**2 - 2  # root at sqrt(2)

x0 = 1.0

root_forward = newton_forward(f, x0)
root_central = newton_central(f, x0)

print("Forward diff root:", root_forward)
print("Central diff root:", root_central)