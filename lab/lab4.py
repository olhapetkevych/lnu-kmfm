"""Вважаючи, що протягом всього періоду часу [0,T] ціна на актив буде коливатися від Smin до Smax
(ціна активу в даний момент часу S0 та ціна виконання K опціону на цей актив також лежать в цьому діапазоні цін),
обчислити наближене значення ціни європейського Call та Put опціонів в початковий момент часу для кожного можливого значення S0 (від Smin до Smax)
за допомогою схеми Кранка-Ніколсона.
Отримані результати подати у вигляді графіка (по осі абсцис - ціна активу S, по осі ординат - обчислені значенні ціни опціону V).
Для перевірки можна використовувати наприклад такі вхідні дані:
Smin=50, Smax=200, K=100, T=0.25, sigma=0.2, r=0.05."""

import numpy as np
from scipy.stats import norm

Smin=50, Smax=200, K=100, T=0.25, sigma=0.2, r=0.05

nu_max = 100
m = 100

t_max = T * sigma**2 / 2
dt = t_max / nu_max
a = np.log(Smin / K)
b = np.log(Smax / K)
dx = (b - a) / m
lambda_ = dt / dx**2
k = 2 * r / sigma**2

#
xmin, xmax = a, b
x = np.linspace(xmin, xmax, m + 1)

#
y0_call = np.maximum(np.exp((k + 1) * x / 2) - np.exp((k - 1) * x / 2), 0)
y0_put = np.maximum(np.exp((k - 1) * x / 2) - np.exp((k + 1) * x / 2), 0)

#
A = np.diag((1 + lambda_) * np.ones(m - 1)) + \
    np.diag(-lambda_ / 2 * np.ones(m - 2), k=1) + \
    np.diag(-lambda_ / 2 * np.ones(m - 2), k=-1)

B = np.diag((1 - lambda_) * np.ones(m - 1)) + \
    np.diag(-lambda_ / 2 * np.ones(m - 2), k=1) + \
    np.diag(-lambda_ / 2 * np.ones(m - 2), k=-1)

#формули Блека-Шоулза
def black_scholes_call_put(S, K, T, r, sigma):
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
    put_price = K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return call_price, put_price

