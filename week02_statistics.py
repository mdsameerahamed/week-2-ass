"""
Week 02 - Mathematics & Statistics for Machine Learning
Study-time Statistics practical assignment.

Data is synthetic and defined in this script; no external dataset is required.
Run: python week02_statistics.py
"""
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

print("WEEK 02 - STUDY-TIME STATISTICS")
print("=" * 42)
print("Study hours:", study_hours.tolist())
print("Quiz marks :", quiz_marks.tolist())

print("\n1. DESCRIPTIVE STATISTICS (study hours)")
print(f"Mean: {np.mean(study_hours):.4f}")
print(f"Median: {np.median(study_hours):.4f}")
print(f"Population variance (ddof=0): {np.var(study_hours, ddof=0):.4f}")
print(f"Sample variance (ddof=1): {np.var(study_hours, ddof=1):.4f}")
print(f"Population standard deviation: {np.std(study_hours, ddof=0):.4f}")
print(f"Sample standard deviation: {np.std(study_hours, ddof=1):.4f}")

print("\n2. DOT PRODUCT")
vector_a = np.array([1, 2, 3])
vector_b = np.array([4, 5, 6])
print(f"A = {vector_a.tolist()}, B = {vector_b.tolist()}")
print(f"A . B = {np.dot(vector_a, vector_b)}")

print("\n3. PAIRED DATA: COVARIANCE AND CORRELATION")
print(f"Population covariance: {np.cov(study_hours, quiz_marks, ddof=0)[0, 1]:.4f}")
print(f"Sample covariance: {np.cov(study_hours, quiz_marks, ddof=1)[0, 1]:.4f}")
correlation = np.corrcoef(study_hours, quiz_marks)[0, 1]
print(f"Pearson correlation: {correlation:.4f}")

print("\n4. OUTLIER TEST (replace 5.0 study hours with 25.0)")
outlier_hours = study_hours.copy()
outlier_hours[-1] = 25.0
print(f"Original mean={np.mean(study_hours):.4f}, median={np.median(study_hours):.4f}, "
      f"population variance={np.var(study_hours, ddof=0):.4f}")
print(f"With outlier mean={np.mean(outlier_hours):.4f}, median={np.median(outlier_hours):.4f}, "
      f"population variance={np.var(outlier_hours, ddof=0):.4f}")

print("\n5. CONSTANT VECTOR TEST")
constant = np.array([5, 5, 5, 5, 5, 5, 5, 5], dtype=float)
constant_std = np.std(constant, ddof=0)
print(f"Constant vector: {constant.tolist()}")
print(f"Standard deviation: {constant_std:.4f}")
if constant_std == 0:
    print("Correlation involving this constant vector is undefined (division by zero); handled safely.")
else:
    print("Correlation:", np.corrcoef(constant, quiz_marks)[0, 1])

print("\n6. GRADIENT DESCENT COMPARISON")
# Standardize the input feature so both learning rates can be compared fairly.
x_scaled = (study_hours - np.mean(study_hours)) / np.std(study_hours)
X = np.column_stack((np.ones(len(x_scaled)), x_scaled))
y = quiz_marks.astype(float)

def gradient_descent(X, y, learning_rate, iterations=200):
    theta = np.zeros(X.shape[1])
    losses = []
    for _ in range(iterations):
        errors = X @ theta - y
        loss = np.mean(errors ** 2) / 2
        losses.append(loss)
        gradient = (X.T @ errors) / len(y)
        theta -= learning_rate * gradient
    final_loss = np.mean((X @ theta - y) ** 2) / 2
    return theta, np.array(losses), final_loss

results = {}
for rate in (0.01, 0.1):
    theta, losses, final_loss = gradient_descent(X, y, rate)
    results[rate] = (theta, losses, final_loss)
    print(f"Learning rate {rate}: initial loss={losses[0]:.4f}, "
          f"final loss={final_loss:.4f}, parameters={theta.round(4).tolist()}")

plt.figure(figsize=(8, 5))
for rate, (_, losses, _) in results.items():
    plt.plot(range(1, len(losses) + 1), losses, label=f"Learning rate = {rate}")
plt.xlabel("Iteration")
plt.ylabel("Loss (MSE / 2)")
plt.title("Gradient Descent: Loss vs Iteration")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(OUTPUT_DIR / "loss_vs_iteration.png", dpi=160)
plt.close()
print(f"Loss plot saved to: {OUTPUT_DIR / 'loss_vs_iteration.png'}")

print("\nOBSERVATIONS")
print("- The mean is greater than the median after adding the high outlier.")
print("- The outlier increases variance much more than it changes the median.")
print("- The correlation is positive, but correlation does not prove causation.")
print("- With standardized input, learning rate 0.1 reduces loss faster here than 0.01.")
print("- A constant vector has zero standard deviation, so its Pearson correlation is undefined.")
