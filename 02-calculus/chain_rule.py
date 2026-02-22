"""
The Chain Rule and Backpropagation
===================================
The chain rule is THE fundamental mathematical principle behind training neural networks.

If y = f(g(x)), then dy/dx = f'(g(x)) * g'(x)

In neural networks:
  Loss -> Output Layer -> Hidden Layer -> Input
  dL/dW1 = dL/dy * dy/dh * dh/dW1   (chain rule!)
"""
import numpy as np

print("=" * 50)
print("  CHAIN RULE = BACKPROPAGATION")
print("=" * 50)

# Simple computational graph: y = (2x + 3)^2
print("\n--- Example: y = (2x + 3)^2 ---")
x = 2.0
# Forward pass
u = 2 * x + 3    # intermediate
y = u ** 2        # output
print(f"x = {x}, u = 2x+3 = {u}, y = u^2 = {y}")

# Backward pass (chain rule)
dy_du = 2 * u     # d(u^2)/du
du_dx = 2         # d(2x+3)/dx
dy_dx = dy_du * du_dx  # chain rule
print(f"dy/du = {dy_du}")
print(f"du/dx = {du_dx}")
print(f"dy/dx = dy/du * du/dx = {dy_dx}")

# Numerical verification
eps = 1e-7
dy_dx_numerical = ((2*(x+eps)+3)**2 - (2*x+3)**2) / eps
print(f"Numerical dy/dx = {dy_dx_numerical:.4f}")

# --- Mini Neural Network Backprop ---
print("\n--- Mini Neural Network Backpropagation ---")
np.random.seed(42)

# Single neuron: y = sigmoid(w*x + b)
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

w, b_param, x_val, y_true = 0.5, 0.1, 1.0, 1.0

# Forward
z = w * x_val + b_param
a = sigmoid(z)
loss = -(y_true * np.log(a) + (1 - y_true) * np.log(1 - a))
print(f"Forward: z={z:.4f}, a=sigmoid(z)={a:.4f}, loss={loss:.4f}")

# Backward (chain rule)
dL_da = -(y_true / a) + (1 - y_true) / (1 - a)
da_dz = a * (1 - a)  # sigmoid derivative
dz_dw = x_val
dz_db = 1

dL_dw = dL_da * da_dz * dz_dw
dL_db = dL_da * da_dz * dz_db
print(f"Gradients: dL/dw = {dL_dw:.4f}, dL/db = {dL_db:.4f}")
print(f"Weight update (lr=0.1): w_new = {w - 0.1 * dL_dw:.4f}")
