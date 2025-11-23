#Реалізувати симуляцію вінерівського процесу (слайд 4 з лекції 2). Намалювати відповідний графік
import matplotlib.pyplot as plt
import numpy as np

T = 1
N = 1000
"""x = [0]
y = [np.random.standard_normal()]
for i in range(1, N):
    x.append(i)
    y.append(y[i - 1] + np.random.standard_normal())

x_points = np.array(x)
y_points = np.array(y)
"""
t = np.linspace(0, T, N + 1)
W = np.sqrt(T / N) * np.random.standard_normal(N)
W = np.insert(np.cumsum(W), 0, 0)
plt.plot(t, W)
plt.show()