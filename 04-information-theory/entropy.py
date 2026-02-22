"""
Information Theory for ML
==========================
Shannon entropy, cross-entropy, and KL divergence are everywhere in ML.

H(X) = -sum P(x) * log P(x)           Shannon entropy
H(P,Q) = -sum P(x) * log Q(x)         Cross-entropy
KL(P||Q) = sum P(x) * log(P(x)/Q(x))  KL divergence

Key connections:
- Cross-entropy loss in classification = H(P_true, P_pred)
- KL divergence in VAEs = regularization term
- Information gain in decision trees = reduction in entropy
"""
import numpy as np

print("=" * 50)
print("  INFORMATION THEORY FOR ML")
print("=" * 50)

def entropy(p):
    p = np.array(p)
    p = p[p > 0]  # avoid log(0)
    return -np.sum(p * np.log2(p))

def cross_entropy(p, q):
    p, q = np.array(p), np.array(q)
    return -np.sum(p * np.log2(q + 1e-15))

def kl_divergence(p, q):
    p, q = np.array(p), np.array(q)
    mask = p > 0
    return np.sum(p[mask] * np.log2(p[mask] / (q[mask] + 1e-15)))

# Entropy examples
print("\n--- Shannon Entropy ---")
print(f"Fair coin [0.5, 0.5]: H = {entropy([0.5, 0.5]):.4f} bits (maximum uncertainty)")
print(f"Biased coin [0.9, 0.1]: H = {entropy([0.9, 0.1]):.4f} bits (low uncertainty)")
print(f"Certain [1.0, 0.0]: H = {entropy([1.0, 0.0]):.4f} bits (no uncertainty)")
print(f"Uniform die [1/6]*6: H = {entropy([1/6]*6):.4f} bits")

# Cross-entropy (classification loss)
print("\n--- Cross-Entropy (Classification Loss) ---")
p_true = [1, 0, 0]  # true label: class 0
q_good = [0.9, 0.05, 0.05]  # good prediction
q_bad = [0.1, 0.5, 0.4]  # bad prediction
print(f"True: {p_true}")
print(f"Good pred {q_good}: CE = {cross_entropy(p_true, q_good):.4f}")
print(f"Bad pred {q_bad}: CE = {cross_entropy(p_true, q_bad):.4f}")
print("Lower cross-entropy = better prediction")

# KL Divergence (VAE loss, distribution matching)
print("\n--- KL Divergence ---")
p = [0.4, 0.3, 0.3]
q = [0.33, 0.33, 0.34]
print(f"P = {p}, Q = {q}")
print(f"KL(P||Q) = {kl_divergence(p, q):.6f}")
print(f"KL(Q||P) = {kl_divergence(q, p):.6f}")
print("Note: KL is NOT symmetric! KL(P||Q) != KL(Q||P)")

# Information gain (decision trees)
print("\n--- Information Gain (Decision Trees) ---")
parent = [0.5, 0.5]  # 50/50 split
left = [0.8, 0.2]    # after split: mostly class 0
right = [0.2, 0.8]   # after split: mostly class 1
n_left, n_right, n_total = 60, 40, 100

ig = entropy(parent) - (n_left/n_total * entropy(left) + n_right/n_total * entropy(right))
print(f"Parent entropy: {entropy(parent):.4f}")
print(f"Weighted child entropy: {n_left/n_total * entropy(left) + n_right/n_total * entropy(right):.4f}")
print(f"Information Gain: {ig:.4f}")
