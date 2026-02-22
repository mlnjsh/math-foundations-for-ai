"""
Vectors and Matrices: The Building Blocks of ML
================================================
Every neural network layer is a matrix multiplication followed by a nonlinearity.
Understanding vectors and matrices is fundamental to understanding deep learning.
"""
import numpy as np

print("=" * 50)
print("  VECTORS AND MATRICES FOR AI")
print("=" * 50)

# --- Vectors ---
print("\n--- Vector Operations ---")
a = np.array([1, 2, 3])
b = np.array([4, 5, 6])

print(f"a = {a}")
print(f"b = {b}")
print(f"Dot product (a . b) = {np.dot(a, b)}")
print(f"L2 norm ||a|| = {np.linalg.norm(a):.4f}")
print(f"Cosine similarity = {np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)):.4f}")
print(f"Projection of a onto b = {(np.dot(a, b) / np.dot(b, b)) * b}")

# --- Matrices ---
print("\n--- Matrix Operations ---")
A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])

print(f"A =\n{A}")
print(f"B =\n{B}")
print(f"A @ B =\n{A @ B}")
print(f"A^T =\n{A.T}")
print(f"det(A) = {np.linalg.det(A):.2f}")
print(f"A^(-1) =\n{np.linalg.inv(A)}")

# --- Connection to Neural Networks ---
print("\n--- Neural Network Layer (y = Wx + b) ---")
W = np.random.randn(3, 4)  # 4 inputs, 3 outputs
x = np.random.randn(4)     # input vector
b_bias = np.random.randn(3)     # bias
y = W @ x + b_bias
print(f"Input shape: {x.shape}")
print(f"Weight matrix shape: {W.shape}")
print(f"Output shape: {y.shape}")
print(f"Output: {y}")
