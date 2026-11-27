import numpy as np

# 8일치 AWS 요금 데이터
x = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
y = np.array([5, 8, 10, 14, 15, 19, 21, 25], dtype=float)

w = 0.0   # 가중치
b = 0.0   # 편향
learning_rate = 0.01
n = len(x)

for epoch in range(1, 2001):
    pred = w * x + b
    error = pred - y             # 부호 주의: (예측 - 실제)

    loss = np.mean(error ** 2)
    dw = 2 * np.mean(error * x)  # w 로 미분
    db = 2 * np.mean(error)      # b 로 미분

    w = w - learning_rate * dw
    b = b - learning_rate * db

    if epoch in (1, 10, 100, 500, 1000, 2000):
        print(f"epoch {epoch:>4}  loss={loss:>9.4f}  w={w:.4f}  b={b:.4f}")

print()
print(f"학습 결과:  y = {w:.4f}x + {b:.4f}")
print(f"호출량 12만 건일 때 예상 비용: {w * 12 + b:.2f} 만원")