import numpy as np
np.random.seed(42)

def cost(p1):
    p2 = 100 - p1
    return .01*p1**2 + 2*p1 + .02*p2**2 + 3*p2

x = np.random.uniform(20, 80, 20)
v = np.zeros(20)
pbest = x.copy()
gbest = min(x, key=cost)
for _ in range(100):
    if _ in (0, 50, 99):
        print(f"Before iteration {_+1:3}: best objective = {cost(gbest):.4f}")
    v = (.5*v + 1.5*np.random.rand(20)*(pbest-x)
         + 1.5*np.random.rand(20)*(gbest-x))
    x = np.clip(x+v, 20, 80)
    mask = cost(x) < cost(pbest)
    pbest[mask] = x[mask]
    gbest = min(pbest, key=cost)
print(f'Generator 1: {gbest:.2f} MW')
print(f'Generator 2: {100-gbest:.2f} MW')
print(f'Total demand: 100 MW')
print(f'Minimum cost: {cost(gbest):.2f}')

print('Generator limits: 20 to 80 MW each')
print(f'Equal-dispatch cost: {cost(50):.2f}')
print(f'Cost saving: {cost(50)-cost(gbest):.2f}')
print(f'Cost reduction: {(1-cost(gbest)/cost(50))*100:.2f}%')
print(f'Power balance error: {abs(gbest+(100-gbest)-100):.6f} MW')
