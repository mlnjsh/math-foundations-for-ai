"""
Singular Value Decomposition (SVD)
===================================
Any matrix A = U @ S @ V^T where:
- U: left singular vectors (orthogonal)
- S: singular values (diagonal, non-negative)
- V: right singular vectors (orthogonal)

Used in: recommendation systems, image compression, NLP (LSA), pseudoinverse
"""
import numpy as np

print("=" * 50)
print("  SINGULAR VALUE DECOMPOSITION")
print("=" * 50)

A = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
U, s, Vt = np.linalg.svd(A, full_matrices=False)

print(f"\nOriginal matrix A ({A.shape}):\n{A}")
print(f"\nU ({U.shape}):\n{np.round(U, 3)}")
print(f"\nSingular values: {np.round(s, 3)}")
print(f"\nV^T ({Vt.shape}):\n{np.round(Vt, 3)}")

# Reconstruction
S = np.diag(s)
A_reconstructed = U @ S @ Vt
print(f"\nReconstruction error: {np.linalg.norm(A - A_reconstructed):.2e}")

# Low-rank approximation (keep only top-k singular values)
print("\n--- Low-Rank Approximation (Image Compression Idea) ---")
for k in range(1, len(s) + 1):
    A_k = U[:, :k] @ np.diag(s[:k]) @ Vt[:k, :]
    error = np.linalg.norm(A - A_k) / np.linalg.norm(A)
    print(f"  Rank-{k}: relative error = {error:.4f}, compression = {k*(A.shape[0]+A.shape[1]+1)}/{A.size}")
