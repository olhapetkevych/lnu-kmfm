#На вхід дається певна сума грошей x та ринкова відсоткова ставка r. Визначити Future Value цієї суми грошей через n років.
x = float(input("x: "))
r = float(input("r: "))
n = int(input("n: "))

FV = x * ((1 + r) ** n)

print("FV:", FV)