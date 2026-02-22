"""
Bayes Theorem
==============
P(A|B) = P(B|A) * P(A) / P(B)

posterior = likelihood * prior / evidence

Foundation of: Bayesian inference, Naive Bayes, probabilistic programming
"""
import numpy as np

print("=" * 50)
print("  BAYES THEOREM")
print("=" * 50)

# Classic example: Medical test
print("\n--- Medical Test Example ---")
p_disease = 0.01        # Prior: 1% of population has the disease
p_positive_given_disease = 0.95   # Sensitivity (true positive rate)
p_positive_given_healthy = 0.05   # False positive rate

# P(positive) = P(pos|disease)*P(disease) + P(pos|healthy)*P(healthy)
p_positive = (p_positive_given_disease * p_disease +
              p_positive_given_healthy * (1 - p_disease))

# Bayes theorem: P(disease | positive test)
p_disease_given_positive = (p_positive_given_disease * p_disease) / p_positive

print(f"Prior P(disease) = {p_disease:.2%}")
print(f"Test sensitivity = {p_positive_given_disease:.2%}")
print(f"False positive rate = {p_positive_given_healthy:.2%}")
print(f"P(positive test) = {p_positive:.4f}")
print(f"P(disease | positive test) = {p_disease_given_positive:.2%}")
print(f"\nSurprising! Even with a positive test, only {p_disease_given_positive:.1%} chance of disease.")
print("This is because the disease is rare (low prior).")

# Bayesian updating with multiple observations
print("\n--- Bayesian Updating (coin flip) ---")
prior = 0.5  # Start with fair coin assumption
observations = [1, 1, 1, 0, 1, 1, 0, 1, 1, 1]  # 1=heads

for i, obs in enumerate(observations):
    # Likelihood: P(obs | p=heads_rate)
    # Simple update assuming Beta-Bernoulli model
    heads_so_far = sum(observations[:i+1])
    total_so_far = i + 1
    posterior = (heads_so_far + 1) / (total_so_far + 2)  # Laplace smoothing
    print(f"  After {total_so_far} flips ({heads_so_far}H): P(biased towards heads) = {posterior:.3f}")
