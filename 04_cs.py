import numpy as np
np.random.seed(42)

def fitness(d):
    return d**2  # illustrative material index

nests = np.random.uniform(2,10,20)
initial = min(fitness(nests))
for _ in range(100):
    if _ in (0, 50, 99):
        print(f"Before iteration {_+1:3}: best objective = {min(fitness(nests)):.4f}")
    u = np.random.normal(0,.6966,20)
    v = np.random.normal(0,1,20)
    levy = u/(abs(v)+1e-10)**(1/1.5)
    new = np.clip(nests+.1*levy,2,10)
    mask = fitness(new) < fitness(nests)
    nests[mask] = new[mask]
    worst = np.argsort(fitness(nests))[-5:]
    nests[worst] = np.random.uniform(2,10,5)
best = min(nests,key=fitness)
print(f'Wire diameter: {best:.2f} mm')
print(f'Material index: {fitness(best):.2f}')

print('Model: illustrative diameter-only optimization')
print('Allowed diameter: 2 to 10 mm')
print(f'Initial best material index: {initial:.4f}')
print(f'Material index reduction: {(1-fitness(best)/initial)*100:.2f}%')
print('Diameter constraint satisfied:', 2 <= best <= 10)
print('Not a validated mechanical spring design.')
