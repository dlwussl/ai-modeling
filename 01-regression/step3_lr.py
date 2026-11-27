import numpy as np

x = np.array([1, 2, 3, 4], dtype=float)
y = np.array([4, 7, 8, 12], dtype=float)


def gradient(a):
    return np.mean(-2 * x * (y - a * x))


for learning_rate in [0.001, 0.05, 0.15]:
    a = 6.5
    history = [a]
    for _ in range(7):
        a = a - learning_rate * gradient(a)
        history.append(a)
    path = " -> ".join(f"{v:.4f}" for v in history)
    print(f"학습률 {learning_rate}")
    print(f"  {path}")
    print()