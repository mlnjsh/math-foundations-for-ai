"""
Convexity in Optimization
===========================
A function is convex if: f(tx + (1-t)y) <= t*f(x) + (1-t)*f(y) for all t in [0,1]

Why it matters:
- Convex functions have a single global minimum (no local minima traps)
- Linear regression, logistic regression, SVM = convex problems (guaranteed optimal)
- Neural networks = non-convex (many local minima, but SGD works surprisingly well)
"""
import numpy as np

print("=" * 50)
print("  CONVEXITY IN OPTIMIZATION")
print("=" * 50)

def is_convex_1d(f, x_range, n_tests=1000):
    """Numerically test convexity via Jensen's inequality."""
    for _ in range(n_tests):
        x1 = np.random.uniform(*x_range)
        x2 = np.random.uniform(*x_range)
        t = np.random.uniform(0, 1)
        if f(t*x1 + (1-t)*x2) > t*f(x1) + (1-t)*f(x2) + 1e-10:
            return False
    return True

# Test functions
functions = {
    "x^2 (convex)": lambda x: x**2,
    "e^x (convex)": lambda x: np.exp(x),
    "|x| (convex)": lambda x: np.abs(x),
    "sin(x) (non-convex)": lambda x: np.sin(x),
    "x^3 (non-convex)": lambda x: x**3,
}

print("\n--- Convexity Tests ---")
for name, f in functions.items():
    result = is_convex_1d(f, (-2, 2))
    print(f"  {name:30s} -> {'CONVEX' if result else 'NOT CONVEX'}")

print("\n--- ML Loss Function Convexity ---")
print("  MSE Loss (linear model):        CONVEX -> guaranteed global minimum")
print("  Cross-entropy (logistic reg):    CONVEX -> guaranteed global minimum")
print("  SVM hinge loss:                  CONVEX -> guaranteed global minimum")
print("  Neural network loss:             NON-CONVEX -> local minima exist")
print("  But: SGD + overparameterization tends to find good solutions anyway!")
