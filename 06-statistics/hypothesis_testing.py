"""
Hypothesis Testing for ML
===========================
Is model A actually better than model B, or is it just random variation?
Hypothesis testing gives us the mathematical framework to answer this.
"""
import numpy as np
from scipy import stats

print("=" * 50)
print("  HYPOTHESIS TESTING FOR ML")
print("=" * 50)

np.random.seed(42)

# A/B Test: Is the new model accuracy significantly better?
print("\n--- A/B Test: Model Comparison ---")
model_a_accuracies = np.random.normal(0.85, 0.03, 30)  # 30 runs of model A
model_b_accuracies = np.random.normal(0.87, 0.03, 30)  # 30 runs of model B

t_stat, p_value = stats.ttest_ind(model_a_accuracies, model_b_accuracies)
print(f"Model A mean accuracy: {model_a_accuracies.mean():.4f}")
print(f"Model B mean accuracy: {model_b_accuracies.mean():.4f}")
print(f"t-statistic: {t_stat:.4f}")
print(f"p-value: {p_value:.4f}")
print(f"Significant at 0.05? {'YES' if p_value < 0.05 else 'NO'}")

# Confidence Intervals
print("\n--- Confidence Intervals ---")
sample = np.random.normal(100, 15, 50)
mean = np.mean(sample)
se = stats.sem(sample)
ci = stats.t.interval(0.95, df=len(sample)-1, loc=mean, scale=se)
print(f"Sample mean: {mean:.2f}")
print(f"95% CI: ({ci[0]:.2f}, {ci[1]:.2f})")
print(f"Interpretation: We are 95% confident the true mean is in this interval.")

# Multiple Comparisons Problem
print("\n--- Multiple Comparisons (Bonferroni Correction) ---")
n_comparisons = 10
alpha = 0.05
corrected_alpha = alpha / n_comparisons
print(f"Comparing {n_comparisons} models pairwise")
print(f"Original alpha: {alpha}")
print(f"Bonferroni corrected alpha: {corrected_alpha}")
print(f"Without correction: ~{1-(1-alpha)**n_comparisons:.1%} chance of false positive")
print(f"With correction: controlled at {alpha:.0%}")
