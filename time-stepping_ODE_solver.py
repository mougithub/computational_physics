"""
compute x(t) numerically, without solving analytically.
Time-stepping ODE solver (Euler Method)
dx/dt = f(x, t)
"""
# Euler time-stepping method:
# Over a small time step Δt, approximate the time derivative by
#     dx/dt ≈ ( x(t + Δt) - x(t) ) / Δt
# Rearranging gives the update rule:
#     x(t + Δt) = x(t) + Δt * f(x(t), t)
# This is the first-order explicit Euler method (a local linear approximation used to evolve the system forward in time) for numerically integrating ordinary differential equations (ODEs).
# Using finite differences:
# dx/dt ≈ (x_new - x_old) / dt
# ⇒ x_new = x_old + dt * f(x_old, t) (Euler method)


def euler_step(f, x, t, dt):
    return x + dt * f(x, t)


def solve_ode(f, x0, t0, t_end, dt):
    x = x0
    t = t0
    trajectory = [(t, x)]

    while t < t_end:
        x = euler_step(f, x, t, dt)
        t += dt
        trajectory.append((t, x))

    return trajectory


# -------- Example: exponential decay --------
def f(x, t):
    return -x

solution = solve_ode(f, x0=1.0, t0=0.0, t_end=5.0, dt=0.1)

for t, x in solution:
    print(f"t = {t:.2f}, x = {x:.4f}")
