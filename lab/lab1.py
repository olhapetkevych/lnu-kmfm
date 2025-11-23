import numpy as np
import matplotlib.pyplot as plt

#Вінерівський процес
def wiener_process(N, dt):
    W = np.sqrt(dt) * np.random.standard_normal(N)
    return np.insert(np.cumsum(W), 0, 0)

#Аналітичний розв'язок
def analytical_solution(S_0, mu, sigma, t, W):
    return S_0 * np.exp((mu - 0.5 * sigma**2) * t + sigma * W)

#метод Ейлера-Маруями
def euler_maruyama(S_0, mu, sigma, dt, W, N):
    S = np.zeros(N + 1)
    S[0] = S_0
    for i in range(N):
        S[i + 1] = S[i] + mu * S[i] * dt + sigma * S[i] * (W[i + 1] - W[i])
    return S

#Метод Мільштейна
def milstein(S_0, mu, sigma, dt, W, N):
    S = np.zeros(N + 1)
    S[0] = S_0
    for i in range(N):
        dW = W[i + 1] - W[i]
        S[i + 1] = S[i] + mu * S[i] * dt + sigma * S[i] * dW + 0.5 * sigma**2 * S[i] * (dW**2 - dt)
    return S

#Обчислення похибки
def calculate_errors(S_0, mu, sigma, T, N_experiments, h_values):
    euler_errors = []
    milstein_errors = []
    for h in h_values:
        N = int(T / h)
        t = np.linspace(0, T, N + 1)
        euler_error = 0
        milstein_error = 0
        for _ in range (N_experiments):
            W = wiener_process(N, h)
            S_analytical = analytical_solution(S_0, mu, sigma, t, W)
            S_euler_maruyama = euler_maruyama(S_0, mu, sigma, h, W, N)
            S_milstein = milstein(S_0, mu, sigma, h, W, N)
            euler_error += np.mean(np.abs(S_euler_maruyama - S_analytical))
            milstein_error += np.mean(np.abs(S_milstein - S_analytical))
        euler_error /= N_experiments
        milstein_error /= N_experiments
        euler_errors.append(euler_error)
        milstein_errors.append(milstein_error)
    return euler_errors, milstein_errors

#Задані параметри
S_0 = 100 #ціна акції на початку
mu = 0.1
sigma = 0.05
T = 1

#---Завдання 1 і 2---
N = 100 #Кількість підінтервалів
t = np.linspace(0, T, N + 1) #Розбиваємо часовий інтервал на підінтервали
dt = T / N
#Зафіксовуємо конкретну траєкторію вінерівського процесу
W = wiener_process(N, dt)
#Розв'язки
S_analytical = analytical_solution(S_0, mu, sigma, t, W)
S_euler_maruyama = euler_maruyama(S_0, mu, sigma, dt, W, N)
S_milstein = milstein(S_0, mu, sigma, dt, W, N)

#Виведення графіків
plt.figure(figsize=(10, 6))
plt.plot(t, S_analytical, label='Аналітичний розв\'язок', color='green')
plt.plot(t, S_euler_maruyama, label='Метод Ейлера-Маруями', color='red', linestyle='dashed')
plt.plot(t, S_milstein, label='Метод Мільштейна', color='blue', linestyle='dotted')
plt.title('Аналіз траєкторій')
plt.xlabel('Час')
plt.ylabel('Ціна акції')
plt.legend()
plt.grid(True)
plt.show()

#---Завдання 3---
N_experiments = 50 #кількість експериментів
h_values = [0.01, 0.005, 0.0025] #похибка
euler_errors, milstein_errors = calculate_errors(S_0, mu, sigma, T, N_experiments, h_values)

#графік похибок
plt.figure(figsize=(10, 6))
plt.plot(h_values, euler_errors, label='Метод Ейлера-Маруями', color='red', marker='o')
plt.plot(h_values, milstein_errors, label='Метод Мільштейна', color='blue', marker='o')
plt.title('Аналіз похибки')
plt.xlabel('h')
plt.ylabel('Усереднена абсолютна похибка')
plt.legend()
plt.grid(True)
plt.show()