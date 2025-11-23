import numpy as np
from scipy.stats import norm

#формули Блека-Шоулза
def black_scholes_call_put(S, E, T, r, sigma):
    d1 = (np.log(S / E) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    call_price = S * norm.cdf(d1) - E * np.exp(-r * T) * norm.cdf(d2)
    put_price = E * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)
    return call_price, put_price

#метод Монте-Карло
def monte_carlo_call_put(S, E, T, r, sigma, N_simulations):
    W = np.random.standard_normal(N_simulations)
    ST = S * np.exp((r - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * W)
    call_payoff = np.maximum(ST - E, 0)
    put_payoff = np.maximum(E - ST, 0)
    call_price = np.exp(-r * T) * np.mean(call_payoff)
    put_price = np.exp(-r * T) * np.mean(put_payoff)
    return call_price, put_price

#Задані параметри європейських Call та Put опціонів
S = 100 #ціна відповідної акції в теперішній момент, $
E = 100 #ціна виконання опціону, $
T = 1 #час виконання опціону, 1 рік
r = 0.05 #відсоткова ставка безризикового активу
mu = 0.1#0.1 #середня річна дохідність акції
sigma = 0.2 #волатильність відповідної акції

#розрахунок вартості європейських Call та Put опціонів за формулами Блека-Шоулза
call_price_bs, put_price_bs = black_scholes_call_put(S, E, T, r, sigma)

#розрахунок вартості європейських Call та Put опціонів за допомогою методу Монте-Карло
N_simulations = 100000 #кількість симуляцій
call_price_mc, put_price_mc = monte_carlo_call_put(S, E, T, r, sigma, N_simulations)

#отримані результати
print('Вартість Call опціону за формулами Блека-Шоулза: ' , call_price_bs)
print('Вартість Put опціону за формулами Блека-Шоулза: ' , put_price_bs)
print('Вартість Call опціону методом Монте-Карло: ' , call_price_mc)
print('Вартість Put опціону методом Монте-Карло: ' , put_price_mc)

#порівняння
print('Різниця у значеннях Call опціонів: ' , call_price_bs - call_price_mc)
print('Різниця у значеннях Put опціонів: ' , put_price_bs - put_price_mc)