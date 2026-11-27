import numpy as np

# AWS 요금 데이터 (4일치)
# x : API 호출량 (만 건)   y : 비용 (만원)
x = np.array([1, 2, 3, 4], dtype=float)
y = np.array([4, 7, 8, 12], dtype=float)

print("x =", x)
print("y =", y)

# 기울기 a 를 0부터 6까지 바꿔가며 손실 계산
for a in range(7):
    pred = a * x                # 예측값
    error = y - pred            # 오차
    loss = np.mean(error ** 2)  # MSE
    print(f"a = {a}  ->  E(a) = {loss:.4f}")