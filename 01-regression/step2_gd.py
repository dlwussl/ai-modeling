import numpy as np

x = np.array([1, 2, 3, 4], dtype=float)
y = np.array([4, 7, 8, 12], dtype=float)


def loss(a):
    return np.mean((y - a * x) ** 2)


def gradient(a):
    # dE/da = -(2/n) * sum( x * (y - a*x) )
    return np.mean(-2 * x * (y - a * x))


a = 6.5               # 시작점
learning_rate = 0.05  # 학습률

print(f"{'반복':>4} | {'a':>10} | {'E(a)':>9} | {'기울기':>10}")
print("-" * 44)
for step in range(6):
    print(f"{step:>4} | {a:>10.7f} | {loss(a):>9.4f} | {gradient(a):>10.4f}")
    a = a - learning_rate * gradient(a)   # 갱신식
print("-" * 44)
print(f"학습 완료:  y = {a:.4f}x")