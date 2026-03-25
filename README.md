# Mathematics Foundations for AI

![Python](https://img.shields.io/badge/Python-3.8+-blue?logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

> The essential mathematics every AI/ML practitioner needs — explained with code, not just theory.

Each chapter covers a core mathematical topic with clear explanations, Python implementations using NumPy/SciPy, and connections to how these concepts appear in modern AI and machine learning.

---

## Learning Roadmap

```
                    Mathematics for AI
                          |
          +---------------+---------------+
          |               |               |
    Linear Algebra    Calculus      Probability
    (Ch. 1)          (Ch. 2)       (Ch. 3)
          |               |               |
          +-------+-------+-------+-------+
                  |               |
          Information Theory  Statistics
            (Ch. 4)           (Ch. 6)
                  |
            Optimization
              (Ch. 5)
                  |
        [Machine Learning / Deep Learning]
```

---

## Chapters

| Ch. | Topic | Key Concepts | AI/ML Application |
|-----|-------|-------------|-------------------|
| 01 | **Linear Algebra** | Vectors, matrices, eigenvalues, SVD | Neural network layers, PCA, embeddings |
| 02 | **Calculus** | Derivatives, chain rule, integrals | Backpropagation, gradient computation |
| 03 | **Probability** | Distributions, Bayes theorem, MLE | Probabilistic models, Bayesian inference |
| 04 | **Information Theory** | Entropy, KL divergence, mutual information | Loss functions, VAEs, decision trees |
| 05 | **Optimization** | Convexity, gradient methods, Lagrange multipliers | Training neural networks, constrained optimization |
| 06 | **Statistics** | Hypothesis testing, regression, bootstrap | Model evaluation, A/B testing, confidence intervals |

---

## Quick Start

```bash
git clone https://github.com/mlnjsh/math-foundations-for-ai.git
cd math-foundations-for-ai
pip install numpy matplotlib scipy sympy

# Run any chapter
python 01-linear-algebra/vectors_and_matrices.py
python 03-probability/bayes_theorem.py
python 04-information-theory/entropy.py
```

---

## Prerequisites

- Basic Python programming
- High school mathematics (algebra, basic functions)
- Curiosity about how AI works under the hood

## Recommended Textbooks

- **Mathematics for Machine Learning** — Deisenroth, Faisal, Ong (free PDF available)
- **Linear Algebra Done Right** — Sheldon Axler
- **Pattern Recognition and Machine Learning** — Christopher Bishop
- **Deep Learning** — Goodfellow, Bengio, Courville (deeplearningbook.org)
- **Information Theory, Inference, and Learning Algorithms** — David MacKay

## License

MIT


---

## Contributors & Domain Experts

<table>
  <tr>
    <td align="center">
      <a href="https://github.com/mlnjsh">
        <img src="https://github.com/mlnjsh.png" width="80px;" alt="Milan Amrut Joshi"/><br />
        <sub><b>Milan Amrut Joshi</b></sub>
      </a><br />
      <sub>Project Author</sub>
    </td>
    <td align="center">
      <a href="https://github.com/3b1b">
        <img src="https://github.com/3b1b.png" width="80px;" alt="3Blue1Brown"/><br />
        <sub><b>3Blue1Brown</b></sub>
      </a><br />
      <sub>Visual math education</sub>
    </td>
    <td align="center">
      <a href="https://github.com/mml-book">
        <img src="https://github.com/mml-book.png" width="80px;" alt="MML Book"/><br />
        <sub><b>MML Book</b></sub>
      </a><br />
      <sub>Math for Machine Learning textbook</sub>
    </td>
  </tr>
</table>
