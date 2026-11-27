import numpy as np
np.random.seed(42)
d = np.array([[0,4,5,3], [4,0,3,5],
              [5,3,0,4], [3,5,4,0]])
p = np.ones((4,4))
best_cost = float('inf')
for _ in range(50):
    if _ in (1, 25, 49):
        print(f"Before iteration {_+1:3}: best objective = {best_cost:.4f}")
    p *= .5
    for ant in range(10):
        route, left = [0], [1,2,3]
        while left:
            i = route[-1]
            prob = p[i,left]/d[i,left]**2
            j = int(np.random.choice(left, p=prob/prob.sum()))
            route.append(j)
            left.remove(j)
        route.append(0)
        cost = sum(d[a,b] for a,b in zip(route,route[1:]))
        if cost < best_cost:
            best_cost, best = cost, route.copy()
        for a,b in zip(route,route[1:]):
            p[a,b] += 1/cost
            p[b,a] += 1/cost
print('Delivery route:', best)
print('Total distance:', best_cost, 'km')

print('Warehouse: 0 | Customers: 1, 2, 3')
print('Route segments:')
for a,b in zip(best,best[1:]): print(f'  {a} -> {b}: {d[a,b]} km')
base = sum(d[a,b] for a,b in zip([0,2,1,3],[2,1,3,0]))
print(f'Baseline route distance: {base} km')
print(f'Distance reduction: {(1-best_cost/base)*100:.2f}%')
print('Customers visited:', len(set(best)-{0}))
