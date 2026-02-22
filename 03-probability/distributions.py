"""
Probability Distributions for ML
==================================
Every ML model either assumes or learns a probability distribution.
Understanding distributions is key to understanding model assumptions.
"""
import numpy as np
from scipy import stats

print("=" * 50)
print("  PROBABILITY DISTRIBUTIONS IN ML")
print("=" * 50)

# Gaussian (Normal) Distribution
print("\n--- Gaussian Distribution ---")
print("Used in: Linear regression (error), Naive Bayes, VAE latent space")
mu, sigma = 0, 1
samples = np.random.normal(mu, sigma, 10000)
print(f"N({mu}, {sigma}^2): mean={np.mean(samples):.4f}, std={np.std(samples):.4f}")
print(f"P(|X| < 1) = {np.mean(np.abs(samples) < 1):.2%} (theory: 68.27%)")
print(f"P(|X| < 2) = {np.mean(np.abs(samples) < 2):.2%} (theory: 95.45%)")

# Bernoulli Distribution
print("\n--- Bernoulli Distribution ---")
print("Used in: Binary classification, logistic regression output")
p = 0.7
samples = np.random.binomial(1, p, 10000)
print(f"Bernoulli(p={p}): mean={np.mean(samples):.4f}, P(X=1)={np.mean(samples):.4f}")

# Categorical / Multinomial
print("\n--- Categorical Distribution ---")
print("Used in: Multi-class classification, softmax output")
probs = [0.1, 0.3, 0.6]
samples = np.random.choice(3, size=10000, p=probs)
print(f"P = {probs}")
print(f"Observed: {[np.mean(samples == i) for i in range(3)]}")

# Poisson Distribution
print("\n--- Poisson Distribution ---")
print("Used in: Count data, rare event modeling")
lam = 5
samples = np.random.poisson(lam, 10000)
print(f"Poisson(lambda={lam}): mean={np.mean(samples):.4f}, var={np.var(samples):.4f}")

# Uniform Distribution
print("\n--- Uniform Distribution ---")
print("Used in: Random initialization, random search, dropout masks")
samples = np.random.uniform(0, 1, 10000)
print(f"U(0,1): mean={np.mean(samples):.4f} (theory: 0.5)")
