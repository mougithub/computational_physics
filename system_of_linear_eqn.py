"""
Solver for systems of linear equations using matrix methods

Solves systems of 3 linear equations with 3 unknowns using two methods:
1. Gaussian Elimination (Row Echelon Form)
2. Matrix Inverse Method
"""

import numpy as np

class LinearEquationSolver:
    
    
    def __init__(self, coefficients=None, constants=None):
        """
        Args:
            coefficients: 3x3 numpy array of coefficients
            constants: 3x1 numpy array of constants
        """
        self.coefficients = coefficients
        self.constants = constants
        
    def input_equations(self):
        print("Enter coefficients for 3 equations with variables x, y, z")
        print("Format: ax + by + cz = d\n")
        
        a = np.zeros((3, 3))
        b = np.zeros((3, 1))
        var_names = ["x", "y", "z"]
        
        for i in range(3):
            print(f"Equation {i + 1}:")
            for j in range(3):
                a[i][j] = float(input(f"  Coefficient of {var_names[j]}: "))
            b[i][0] = float(input(f"  Constant (right side): "))
            print()
        
        self.coefficients = a
        self.constants = b
        return a, b
    
    def solve_gaussian_elimination(self):
        """ Solve using Gaussian Elimination (Forward Elimination + Back Substitution)
        """
        if self.coefficients is None or self.constants is None:
            raise ValueError("Coefficients and constants must be set first")
        
        # Create augmented matrix [A|b]
        A = np.append(self.coefficients, self.constants, axis=1)
        
        # Forward elimination
        for m in range(len(A) - 1):
            for i in range(m + 1, len(A)):
                factor = A[i][m] / A[m][m]
                for j in range(m, len(A[0])):
                    A[i][j] = A[i][j] - A[m][j] * factor
        
        # Back substitution
        z = A[2][3] / A[2][2]
        y = (A[1][3] - A[1][2] * z) / A[1][1]
        x = (A[0][3] - A[0][1] * y - A[0][2] * z) / A[0][0]
        
        return x, y, z
    
    def solve_matrix_inverse(self):
        """
        Solve using Matrix Inverse Method (X = A⁻¹B)
        """
        if self.coefficients is None or self.constants is None:
            raise ValueError("Coefficients and constants must be set first")
        
        det = np.linalg.det(self.coefficients)
        
        if abs(det) < 1e-10:
            raise ValueError("Matrix is singular (determinant = 0). No unique solution exists.")
        
        # Calculate inverse and multiply by constants
        inverse = np.linalg.inv(self.coefficients)
        solution = inverse @ self.constants
        
        return solution.flatten()
    
    def display_solution(self, method_name, solution):
        print(f"\n{'='*50}")
        print(f"Solution using {method_name}:")
        print(f"{'='*50}")
        if isinstance(solution, tuple):
            x, y, z = solution
        else:
            x, y, z = solution[0], solution[1], solution[2]
        
        print(f"x = {x:.6f}")
        print(f"y = {y:.6f}")
        print(f"z = {z:.6f}")
        print(f"{'='*50}\n")


def main():
    
    # Example 1:
    print("Example System:")
    print("6x + y + z = 20")
    print("x + 4y - z = 6")
    print("x - y + 5z = 7\n")
    
    A = np.array([[6, 1, 1], 
                  [1, 4, -1], 
                  [1, -1, 5]], dtype=float)
    b = np.array([[20], [6], [7]], dtype=float)
    
    solver = LinearEquationSolver(A, b)
    
    # Method 1: Gaussian Elimination
    solution_gauss = solver.solve_gaussian_elimination()
    solver.display_solution("Gaussian Elimination", solution_gauss)
    
    # Method 2: Matrix Inverse
    solution_inverse = solver.solve_matrix_inverse()
    solver.display_solution("Matrix Inverse Method", solution_inverse)
    
    # Verify both methods give same result
    print("Verification:")
    print(f"Methods agree: {np.allclose(solution_gauss, solution_inverse)}\n")
    
    # Interactive mode
    print("\n" + "="*50)
    response = input("Would you like to solve your own system? (y/n): ")
    
    if response.lower() == 'y':
        solver_interactive = LinearEquationSolver()
        solver_interactive.input_equations()
        
        try:
            solution_gauss = solver_interactive.solve_gaussian_elimination()
            solver_interactive.display_solution("Gaussian Elimination", solution_gauss)
            
            solution_inverse = solver_interactive.solve_matrix_inverse()
            solver_interactive.display_solution("Matrix Inverse Method", solution_inverse)
        except ValueError as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()