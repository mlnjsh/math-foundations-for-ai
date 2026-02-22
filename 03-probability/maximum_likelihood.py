"""
Maximum Likelihood Estimation (MLE)
=====================================
Find parameters theta that maximize P(data | theta).

Equivalently: minimize negative log-likelihood (NLL).

Almost all ML training is MLE in disguise:
- Linear regression: MLE with Gaussian noise assumption
- Logistic regression: MLE with Bernoulli distribution
- Neural networks: MLE with cross-entropy loss
"""
import numpy as np
from scipy.optimize import minimize_scalar

print("=" * 50)
print("  MAXIMUM LIKELIHOOD ESTIMATION")
print("=" * 50)

# MLE for Gaussian parameters
print("\n--- MLE for Gaussian Distribution ---")
np.random.seed(42)
true_mu, true_sigma = 5.0, 2.0
data = np.random.normal(true_mu, true_sigma, 100)

mle_mu = np.mean(data)
mle_sigma = np.std(data)  # MLE estimate (biased)

print(f"True parameters: mu={true_mu}, sigma={true_sigma}")
print(f"MLE estimates:   mu={mle_mu:.4f}, sigma={mle_sigma:.4f}")

# MLE for Bernoulli (coin flip)
print("\n--- MLE for Bernoulli (Coin Flip) ---")
flips = np.array([1, 1, 0, 1, 1, 1, 0, 1, 0, 1])
mle_p = np.mean(flips)
print(f"Data: {flips}")
print(f"MLE estimate of P(heads) = {mle_p:.2f}")

# Show why MSE = MLE with Gaussian noise
print("\n--- Why MSE Loss = MLE ---")
print("If y = f(x) + epsilon, epsilon ~ N(0, sigma^2)")
print("Then log P(y|x,theta) = -1/(2*sigma^2) * (y - f(x))^2 + const")
print("Maximizing log-likelihood = Minimizing squared error!")
print("This is why we use MSE for regression.")

print("\n--- Why Cross-Entropy = MLE ---")
print("If y ~ Bernoulli(p), p = sigmoid(w*x)")
print("Then log P(y|x,w) = y*log(p) + (1-y)*log(1-p)")
print("Maximizing this = Minimizing binary cross-entropy!")
print("This is why we use cross-entropy for classification.")
