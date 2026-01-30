"""
Numerical simulation of a nonlinear dynamical system
using fourth-order Runge–Kutta (RK4).
Simulates a nonlinear spherical pendulum–like second-order ODE system by:
#Solving coupled ODEs using Runge–Kutta 4
#Converting angles → 3D Cartesian trajectory
State variables (spherical):
- theta(t)-> position(angle), theta_dot(t)-> velocity
- phi(t)->orientation
Output:
- 3D trajectory
- x(t), y(t), z(t)
x = lsinθcosϕ
y = lsinθsinϕ
z = - lcosθ	

Main question: How do the angular variables 𝜃(𝑡) and ϕ(t) evolve under gravity, damping, and conserved angular momentum, and what 3-D path results?
"""
import math
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

g = 9.81 #GRAVITY
l = 0.8 #LENGTH
b = 0.02 #DAMPING
h = 1.0 #ANGULAR_MOMENTUM about the vertical axis

# Equations of motion for a spherical pendulum:
# θ̇ = θ′
# d²θ/dt² = (h² cosθ)/(sin³θ) − (g/l) sinθ − b dθ/dt
# where,
# θ¨ = (h^2 cosθ) / sin^3θ   # centrifugal term
#       − (g / l) sinθ      # gravity
#       − b θ̇              # damping
#
# φ̇ = h / sin^2θ            # azimuthal motion (angular momentum conservation)

def derivatives(state): 
    """
    state = [theta, theta_dot, phi]
    """
    theta, theta_dot, phi = state

    dtheta = theta_dot

    dtheta_dot = (
        (h**2 * np.cos(theta)) / (np.sin(theta)**3)
        - (g / l) * np.sin(theta)
        - b * theta_dot
    )

    dphi = h / (np.sin(theta)**2)

    return np.array([dtheta, dtheta_dot, dphi])

#RK4 integration
def rk4_step(state, dt):
    k1 = derivatives(state)
    k2 = derivatives(state + dt * k1 / 2)
    k3 = derivatives(state + dt * k2 / 2)
    k4 = derivatives(state + dt * k3)

    return state + dt * (k1 + 2*k2 + 2*k3 + k4) / 6

#simulate
dt = 0.01
t_max = 100
steps = int(t_max / dt)

state = np.array([np.pi/12, np.pi/2, 0.0])  # initial [theta, theta_dot, phi]

trajectory = np.zeros((steps, 3))

for i in range(steps):
    state = rk4_step(state, dt)

    theta, _, phi = state
    trajectory[i] = [
        l * np.sin(theta) * np.cos(phi),
        l * np.sin(theta) * np.sin(phi),
        -l * np.cos(theta)
    ]

# plot
fig = plt.figure()
ax = fig.add_subplot(111, projection="3d")

ax.plot(trajectory[:, 0],
        trajectory[:, 1],
        trajectory[:, 2])

ax.set_title("Nonlinear Pendulum Trajectory (RK4)")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.set_zlabel("z")

plt.show()