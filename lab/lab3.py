"""Нехай маємо європейські та американські Call та Put опціони з такими параметрами:
- ціна відповідної акції в теперішній момент S=100$,
- ціна виконання опціону E=100$,
- час виконання опціону T = 1 рік,
- відсоткова ставка безризикового активу r=0.05,
- волатильність відповідної акції sigma=0.2.
Розробити програму, яка розраховує вартість європейських та американських Call та Put опціонів в теперішній момент часу t=0 за допомогою біноміального методу.
Для європейських Call та Put опціонів порівняти отримані результати з результатами, отриманими за формулами Блека-Шоулза."""

import numpy as np
from scipy.stats import norm

#формули Блека-Шоулза
def black_scholes_call_put(S, E, T, r, sigma):
    d1 = (np.log(S / E) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - E * np.exp(-r * T) * norm.cdf(d2)
    put_price = E * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return call_price, put_price

#біноміальний метод
def binomial_method(S, E, T, r, sigma, M, option_type, american):
    dt = T / M
    u = np.exp(sigma * np.sqrt(dt))
    d = 1 / u
    p = (np.exp(r * dt) - d) / (u - d)

    stock_tree = np.zeros((M + 1, M + 1))
    for i in range(M + 1):
        for j in range(i + 1):
            stock_tree[j, i] = S * (u**(i - j)) * (d**j)
    
    v = np.zeros((M + 1, M + 1))
    if (option_type == 'call'):
        v[:, M] = np.maximum(0, stock_tree[:, M] - E)
    else:
        v[:, M] = np.maximum(0, E - stock_tree[:, M])

    for i in range(M - 1, -1, -1):
        for j in range(i + 1):
            _v = 0
            if american:
                if option_type == "call":
                    _v = max(stock_tree[j, i] - E, 0)
                else:
                    _v = max(E - stock_tree[j, i], 0)
            v[j, i] = max(_v,  np.exp(-r * dt) * (p * v[j, i + 1] + (1 - p) * v[j + 1, i + 1]))
    return v[0, 0]

#Задані параметри європейських та америкаських Call та Put опціонів
S = 100 #ціна відповідної акції в теперішній момент, $
E = 100 #ціна виконання опціону, $
T = 1 #час виконання опціону, 1 рік
r = 0.05 #відсоткова ставка безризикового активу
sigma = 0.2 #волатильність відповідної акції

#розрахунок вартості європейських Call та Put опціонів за формулами Блека-Шоулза
call_price_bs, put_price_bs = black_scholes_call_put(S, E, T, r, sigma)

#розрахунок вартості Call та Put опціонів за допомогою біноміального методу
M = 100
call_price_euro_binomial = binomial_method(S, E, T, r, sigma, M, option_type="call", american=False)
put_price_euro_binomial = binomial_method(S, E, T, r, sigma, M, option_type="put", american=False)
call_price_american_binomial = binomial_method(S, E, T, r, sigma, M, option_type="call", american=True)
put_price_american_binomial = binomial_method(S, E, T, r, sigma, M, option_type="put", american=True)

#отримані результати
print('Вартість європейського Call опціону за формулами Блека-Шоулза: ', call_price_bs)
print('Вартість європейського Put опціону за формулами Блека-Шоулза: ', put_price_bs)
print('Вартість європейського Call опціону за біноміальним методом: ', call_price_euro_binomial)
print('Вартість європейського Put опціону за біноміальним методом: ', put_price_euro_binomial)
print('Вартість американського Call опціону за біноміальним методом: ', call_price_american_binomial)
print('Вартість американського Put опціону за біноміальним методом: ', put_price_american_binomial)

#порівняння
print('Різниця у значеннях європейських Call опціонів: ' , call_price_bs - call_price_euro_binomial)
print('Різниця у значеннях європейських Put опціонів: ' , put_price_bs - put_price_euro_binomial)