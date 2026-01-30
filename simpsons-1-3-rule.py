"""
Simpson's 1/3 Rule for Numerical Integration:

This module implements Simpson's 1/3 Rule, a numerical method for 
approximating definite integrals. The rule approximates the area under 
a curve by fitting parabolas through consecutive sets of three points.

Formula:
∫[a,b] f(x)dx ≈ (h/3)[f(x₀) + 4(f(x₁) + f(x₃) + ... + f(xₙ₋₁)) 
                      + 2(f(x₂) + f(x₄) + ... + f(xₙ₋₂)) + f(xₙ)]

where h = (b - a) / n, and n must be even.
"""
# Pattern: First term + 4×(odd indices) + 2×(even indices) + Last term

import math

def simpson_approximation(fx, a, b, n):


    dx = (b-a)/n

    summation = 0

    for i in range(1, n):	# iterate from 1 to n-1
        if i % 2 == 1:		# if i is odd
            summation += 4 * fx(dx * i + a)
        elif i % 2 == 0:	# if i is even
            summation += 2 * fx(dx * i + a)

    summation += fx(a) # add f(x₀) - first point
    summation += fx(b) # add f(xₙ) - last point

    approximate_integral = dx * summation / 3



    return approximate_integral

def f_sqr(x):
    return x*x


print(simpson_approximation(math.cos, 0, math.pi/2, 900))
print(simpson_approximation(math.sin, 0, math.pi/2, 900))
print(simpson_approximation(f_sqr,0,10.0,900))


