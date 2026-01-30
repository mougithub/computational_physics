
""" Runge-Kutta methods for solving driven_damped_pendulum

Solves the second-order differential equation:
    θ'' + q·θ' + sin(θ) = b·cos(ω·t)

Where:
    - θ: angular displacement
    - q: damping coefficient
    - b: driving force amplitude
    - ω: driving frequency

This implementation provides:
    - RK4 (4th order) - fast and accurate for most applications
    - RK6 (6th order) - higher accuracy with more computations
    - RK-N (arbitrary order) - generalized method for research purposes

"""
# Rungee Kutta methods is implicit or explicit iterative method used for finding the solution curve of a differential EQ
# at first I convert the given differential EQ in the form like below
#
#    y' = f(x,y)  [ y(x0) = y0 which is given initial condition ]
#
#                                  s
# Then the rule is  y_t+h = y_t + h*Î£a_i*k_i  ----------------------(1)
#                                  i
# where
#                       s
#       k_i = f(y_t + h*Î£B_ij*k_j, t_n + Î±_i*h)         where s represent which order RK method
#                      j=1



import numpy as np
import matplotlib.pyplot as plt


class RungeKuttaSolver:
    
    def __init__(self, b=0.9, q=1.0, omega=2.0/3.0):
       
        self.b = b
        self.q = q
        self.omega = omega
    
    def position_derivative(self, y1, y2, t):
        """1st derivative: dθ/dt = θ' """
        return y2
    
    def velocity_derivative(self, y1, y2, t):
        """2nd derivative: dθ'/dt = -q·θ' - sin(θ) + b·cos(ω·t)  """
        return self.b * np.cos(self.omega * t) - self.q * y2 - np.sin(y1)
    
    """
        y1_0 : Initial position θ(0)
        y2_0 : Initial velocity θ'(0)
        h : Time step
        t_max : Maximum simulation time
        
    """
    def solve_rk4(self, y1_0=0, y2_0=1, h=0.1, t_max=100):
      
        y1 = [y1_0]
        y2 = [y2_0]
        time = [0]
        t = 0
        
        while t < t_max:
            k1_y1 = h * self.position_derivative(y1[-1], y2[-1], t)
            k1_y2 = h * self.velocity_derivative(y1[-1], y2[-1], t)
            
            k2_y1 = h * self.position_derivative(y1[-1] + k1_y1/2, y2[-1] + k1_y2/2, t + h/2)
            k2_y2 = h * self.velocity_derivative(y1[-1] + k1_y1/2, y2[-1] + k1_y2/2, t + h/2)
            
            k3_y1 = h * self.position_derivative(y1[-1] + k2_y1/2, y2[-1] + k2_y2/2, t + h/2)
            k3_y2 = h * self.velocity_derivative(y1[-1] + k2_y1/2, y2[-1] + k2_y2/2, t + h/2)
            
            k4_y1 = h * self.position_derivative(y1[-1] + k3_y1, y2[-1] + k3_y2, t + h)
            k4_y2 = h * self.velocity_derivative(y1[-1] + k3_y1, y2[-1] + k3_y2, t + h)
            
            y1.append(y1[-1] + (k1_y1 + 2*k2_y1 + 2*k3_y1 + k4_y1) / 6)
            y2.append(y2[-1] + (k1_y2 + 2*k2_y2 + 2*k3_y2 + k4_y2) / 6)
            
            t += h
            time.append(t)
        
        return np.array(time), np.array(y1), np.array(y2)
    
    def solve_rk6(self, y1_0=0, y2_0=1, h=0.1, t_max=100):
        
        y1 = [y1_0]
        y2 = [y2_0]
        time = [0]
        t = 0
        
        sqrt21 = np.sqrt(21)
        
        while t < t_max:

            # compute k coefficients for position
            k1 = h * self.position_derivative(y1[-1], y2[-1], t)
            k2 = h * self.position_derivative(y1[-1] + k1, y2[-1] + k1, t)
            k3 = h * self.position_derivative(y1[-1] + h/2, y2[-1] + (3*k1 + k2)/8, t)
            k4 = h * self.position_derivative(y1[-1] + 2*h/3, y2[-1] + (8*k1 + 2*k2 + 8*k3)/27, t)
            k5 = h * self.position_derivative(
                y1[-1] + (7 - sqrt21) * h/14,
                y2[-1] + (3*(3*sqrt21 - 7)*k1 - 8*(7 - sqrt21)*k2 + 48*(7 - sqrt21)*k3 - 3*(21 - sqrt21)*k4) / 392,
                t
            )
            k6 = h * self.position_derivative(
                y1[-1] + (7 + sqrt21) * h/14,
                y2[-1] + (-5*(231 + 51*sqrt21)*k1 - 40*(7 + sqrt21)*k2 - 320*sqrt21*k3 + 3*(21 + 121*sqrt21)*k4 + 392*(6 + sqrt21)*k5) / 1960,
                t
            )
            k7 = h * self.position_derivative(
                y1[-1] + h,
                y2[-1] + (15*(22 + 7*sqrt21)*k1 + 120*k2 + 40*(7*sqrt21 - 5)*k3 - 63*(3*sqrt21 - 2)*k4 - 14*(49 + 9*sqrt21)*k5 + 70*(7 - sqrt21)*k6) / 180,
                t
            )
            
            # compute k coefficients for velocity (same structure)
            l1 = h * self.velocity_derivative(y1[-1], y2[-1], t)
            l2 = h * self.velocity_derivative(y1[-1] + l1, y2[-1] + l1, t)
            l3 = h * self.velocity_derivative(y1[-1] + h/2, y2[-1] + (3*l1 + l2)/8, t)
            l4 = h * self.velocity_derivative(y1[-1] + 2*h/3, y2[-1] + (8*l1 + 2*l2 + 8*l3)/27, t)
            l5 = h * self.velocity_derivative(
                y1[-1] + (7 - sqrt21) * h/14,
                y2[-1] + (3*(3*sqrt21 - 7)*l1 - 8*(7 - sqrt21)*l2 + 48*(7 - sqrt21)*l3 - 3*(21 - sqrt21)*l4) / 392,
                t
            )
            l6 = h * self.velocity_derivative(
                y1[-1] + (7 + sqrt21) * h/14,
                y2[-1] + (-5*(231 + 51*sqrt21)*l1 - 40*(7 + sqrt21)*l2 - 320*sqrt21*l3 + 3*(21 + 121*sqrt21)*l4 + 392*(6 + sqrt21)*l5) / 1960,
                t
            )
            l7 = h * self.velocity_derivative(
                y1[-1] + h,
                y2[-1] + (15*(22 + 7*sqrt21)*l1 + 120*l2 + 40*(7*sqrt21 - 5)*l3 - 63*(3*sqrt21 - 2)*l4 - 14*(49 + 9*sqrt21)*l5 + 70*(7 - sqrt21)*l6) / 180,
                t
            )
            
            # update using weighted sum
            y1.append(y1[-1] + (9*k1 + 64*k3 + 49*k5 + 49*k6 + 9*k7) / 180)
            y2.append(y2[-1] + (9*l1 + 64*l3 + 49*l5 + 49*l6 + 9*l7) / 180)
            
            t += h
            time.append(t)
        
        return np.array(time), np.array(y1), np.array(y2)


def plot_results(time_rk4, y1_rk4, y2_rk4, time_rk6, y1_rk6, y2_rk6):
    
    fig = plt.figure(figsize=(15, 10))
    
    # RK4 time series
    ax1 = plt.subplot(2, 3, 1)
    ax1.plot(time_rk4, y1_rk4, 'b-', label='θ(t)', linewidth=1)
    ax1.plot(time_rk4, y2_rk4, 'r-', label="θ'(t)", linewidth=1)
    ax1.set_xlabel('Time (s)')
    ax1.set_ylabel('Value')
    ax1.set_title('RK4: Time Series')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # RK4 phase space
    ax2 = plt.subplot(2, 3, 2)
    ax2.plot(y1_rk4, y2_rk4, 'b-', linewidth=0.5)
    ax2.set_xlabel('θ (position)')
    ax2.set_ylabel("θ' (velocity)")
    ax2.set_title('RK4: Phase Space')
    ax2.grid(True, alpha=0.3)
    
    # RK6 time series
    ax3 = plt.subplot(2, 3, 4)
    ax3.plot(time_rk6, y1_rk6, 'b-', label='θ(t)', linewidth=1)
    ax3.plot(time_rk6, y2_rk6, 'r-', label="θ'(t)", linewidth=1)
    ax3.set_xlabel('Time (s)')
    ax3.set_ylabel('Value')
    ax3.set_title('RK6: Time Series')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # RK6 phase space
    ax4 = plt.subplot(2, 3, 5)
    ax4.plot(y1_rk6, y2_rk6, 'g-', linewidth=0.5)
    ax4.set_xlabel('θ (position)')
    ax4.set_ylabel("θ' (velocity)")
    ax4.set_title('RK6: Phase Space')
    ax4.grid(True, alpha=0.3)
    
    # Comparison phase space
    ax5 = plt.subplot(2, 3, 3)
    ax5.plot(y1_rk4, y2_rk4, 'b-', linewidth=0.5, label='RK4', alpha=0.7)
    ax5.plot(y1_rk6, y2_rk6, 'r-', linewidth=0.5, label='RK6', alpha=0.7)
    ax5.set_xlabel('θ (position)')
    ax5.set_ylabel("θ' (velocity)")
    ax5.set_title('Comparison: Phase Space')
    ax5.legend()
    ax5.grid(True, alpha=0.3)
    
    # Difference plot
    ax6 = plt.subplot(2, 3, 6)
    # Interpolate to compare at same time points
    min_len = min(len(y1_rk4), len(y1_rk6))
    diff = np.abs(y1_rk4[:min_len] - y1_rk6[:min_len])
    ax6.semilogy(time_rk4[:min_len], diff, 'k-', linewidth=1)
    ax6.set_xlabel('Time (s)')
    ax6.set_ylabel('|θ_RK4 - θ_RK6|')
    ax6.set_title('Absolute Difference (RK4 vs RK6)')
    ax6.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('driven_damped_pendulum_rk_comparison.pdf', dpi=300)
    plt.show()


def main():
    
    # initialize solver
    solver = RungeKuttaSolver(b=0.9, q=1.0, omega=2.0/3.0)
    
    # Solve using RK4
    print("Solving with RK4...")
    time_rk4, y1_rk4, y2_rk4 = solver.solve_rk4(y1_0=0, y2_0=1, h=0.1, t_max=100)
    print(f" RK4 complete: {len(time_rk4)} time steps")
    
    # Solve using RK6
    print("Solving with RK6...")
    time_rk6, y1_rk6, y2_rk6 = solver.solve_rk6(y1_0=0, y2_0=1, h=0.1, t_max=100)
    print(f" RK6 complete: {len(time_rk6)} time steps")
    
    # Calculate some statistics
    print("\nResults Summary:")
    print(f"  RK4 - Final position: θ={y1_rk4[-1]:.6f}, velocity: θ'={y2_rk4[-1]:.6f}")
    print(f"  RK6 - Final position: θ={y1_rk6[-1]:.6f}, velocity: θ'={y2_rk6[-1]:.6f}")
    print(f"  Difference: Δθ={abs(y1_rk4[-1] - y1_rk6[-1]):.6e}")
    
    # Plot results
    print("\nGenerating plots...")
    plot_results(time_rk4, y1_rk4, y2_rk4, time_rk6, y1_rk6, y2_rk6)
    

if __name__ == "__main__":
    main()