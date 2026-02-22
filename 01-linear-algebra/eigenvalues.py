"""
Eigenvalues and Eigenvectors
=============================
Eigenvectors are directions that remain unchanged under a linear transformation.
Eigenvalues tell you how much the transformation stretches in that direction.

Key in ML: PCA uses eigenvectors of the covariance matrix to find
the directions of maximum variance in data.
"""
import numpy as np

print("=" * 50)
print("  EIGENVALUES AND EIGENVECTORS")
print("=" * 50)

# Symmetric matrix (like a covariance matrix)
A = np.array([[4, 2], [2, 3]])
eigenvalues, eigenvectors = np.linalg.eigh(A)

print(f"\nMatrix A:\n{A}")
print(f"\nEigenvalues: {eigenvalues}")
print(f"Eigenvectors:\n{eigenvectors}")

# Verify: A @ v = lambda * v
for i in range(len(eigenvalues)):
    v = eigenvectors[:, i]
    lam = eigenvalues[i]
    Av = A @ v
    lam_v = lam * v
    print(f"\nA @ v{i+1} = {Av}")
    print(f"lambda{i+1} * v{i+1} = {lam_v}")
    print(f"Equal: {np.allclose(Av, lam_v)}")

# PCA connection
print("\n--- PCA Connection ---")
np.random.seed(42)
data = np.random.randn(100, 2) @ np.array([[2, 1], [1, 3]])
cov = np.cov(data, rowvar=False)
evals, evecs = np.linalg.eigh(cov)
print(f"Data covariance:\n{cov}")
print(f"Principal components (eigenvectors): directions of max variance")
print(f"Variance along PC1: {evals[1]:.4f}")
print(f"Variance along PC2: {evals[0]:.4f}")
print(f"Variance explained by PC1: {evals[1]/sum(evals):.1%}")
