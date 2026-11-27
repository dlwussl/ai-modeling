import numpy as np
from sklearn.linear_model import LinearRegression

x = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
y = np.array([5, 8, 10, 14, 15, 19, 21, 25], dtype=float)

# sklearn 은 입력을 2차원으로 요구한다 (샘플 수, Feature 수)
X = x.reshape(-1, 1)
print("X.shape =", X.shape)

model = LinearRegression()
model.fit(X, y)

print(f"w (coef_)      = {model.coef_[0]:.4f}")
print(f"b (intercept_) = {model.intercept_:.4f}")
print(f"호출량 12만 건일 때 예상 비용: {model.predict([[12]])[0]:.2f} 만원")