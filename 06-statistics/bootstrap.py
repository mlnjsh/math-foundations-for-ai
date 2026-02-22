"""
Bootstrap Methods
==================
Estimate uncertainty of any statistic by resampling with replacement.
No assumptions about the underlying distribution needed!

Used in: confidence intervals for model metrics, random forests, bagging
"""
import numpy as np

print("=" * 50)
print("  BOOTSTRAP METHODS")
print("=" * 50)

np.random.seed(42)

# Bootstrap confidence interval for model accuracy
print("\n--- Bootstrap CI for Model Accuracy ---")
test_predictions = np.random.binomial(1, 0.87, 200)  # 200 test samples
observed_accuracy = test_predictions.mean()

n_bootstrap = 10000
bootstrap_accuracies = []
for _ in range(n_bootstrap):
    boot_sample = np.random.choice(test_predictions, size=len(test_predictions), replace=True)
    bootstrap_accuracies.append(boot_sample.mean())

bootstrap_accuracies = np.array(bootstrap_accuracies)
ci_lower = np.percentile(bootstrap_accuracies, 2.5)
ci_upper = np.percentile(bootstrap_accuracies, 97.5)

print(f"Observed accuracy: {observed_accuracy:.4f}")
print(f"Bootstrap 95% CI: ({ci_lower:.4f}, {ci_upper:.4f})")
print(f"Bootstrap std: {bootstrap_accuracies.std():.4f}")

# Bootstrap for comparing two models
print("\n--- Bootstrap Model Comparison ---")
model_a_preds = np.random.binomial(1, 0.85, 200)
model_b_preds = np.random.binomial(1, 0.88, 200)

diff_boots = []
for _ in range(n_bootstrap):
    idx = np.random.choice(200, size=200, replace=True)
    diff = model_b_preds[idx].mean() - model_a_preds[idx].mean()
    diff_boots.append(diff)

diff_boots = np.array(diff_boots)
print(f"Model A accuracy: {model_a_preds.mean():.4f}")
print(f"Model B accuracy: {model_b_preds.mean():.4f}")
print(f"Difference 95% CI: ({np.percentile(diff_boots, 2.5):.4f}, {np.percentile(diff_boots, 97.5):.4f})")
print(f"P(B > A): {(diff_boots > 0).mean():.2%}")
