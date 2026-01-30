"""
This is a static, non-time-dependent kinematic model.
Models lateral deviation using a quadratic empirical law and visualizes:
#Before-bounce deviation
#After-bounce deviation

y = 0.0077 * Cs * x^2
where,
     y is the Bowling crease
     x is the Bounce point
     Cs is the side force coefficient (0.4)
"""
import matplotlib.pyplot as plt
import math
import numpy as np

# Side force coefficient Cs
Cs = 0.4;

def f(x):
    return .0077*Cs*x*x;


#(x₁, y₁) → deviation before bounce
#(x₂, y₂) → deviation after bounce

x1 = np.arange(1.22, 19.9, 0.1)
y1 = f(x1)

x2 = np.arange(0, 4.12, 0.1)
y2 = f(x2)

print(x2, y2);

# before bouncing
plt.subplot(121);
plt.plot(y1,x1, "ro");
plt.xlabel("Bowling Crease");
plt.ylabel("Bounce point( Deviation before bouncing)")
plt.legend("Point of Bouncing")
plt.grid(True);

# after bouncing
plt.subplot(122);
plt.plot(x2,y2, "bo");
plt.xlabel("Stamp to interaction point");
plt.ylabel("Bounce point( Deviation after bouncing)")
plt.legend("Point of Bouncing")
plt.grid(True);
plt.show();