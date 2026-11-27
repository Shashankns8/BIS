import numpy as np
np.random.seed(42)
cities = np.array([[0,0],[1,0],[2,0],[0,1],[0,2]])
demand = [0,2,2,3,3]

def routes(order):
    result, route, load = [], [0], 0
    for c in order:
        if load+demand[c]>5:
            result.append(route+[0])
            route,load = [0],0
        route.append(int(c))
        load += demand[c]
    return result+[route+[0]]

def fitness(order):
    return sum(np.linalg.norm(cities[a]-cities[b])
               for r in routes(order) for a,b in zip(r,r[1:]))

grid = np.array([np.random.permutation([1,2,3,4])
                 for _ in range(9)]).reshape(3,3,4)
initial = min(map(fitness, grid.reshape(9,4)))
for _ in range(50):
    if _ in (0, 25, 49):
        print(f"Before iteration {_+1:3}: best objective = {min(map(fitness,grid.reshape(9,4))):.4f}")
    new = grid.copy()
    for i in range(3):
        for j in range(3):
            neighbours = [grid[i,j],grid[(i+1)%3,j],
                          grid[(i-1)%3,j],grid[i,(j+1)%3],
                          grid[i,(j-1)%3]]
            parent = min(neighbours,key=fitness)
            child = parent.copy()
            a,b = np.random.choice(4,2,replace=False)
            child[a],child[b] = child[b],child[a]
            new[i,j] = min([parent,child],key=fitness)
    grid = new
best = min(grid.reshape(9,4),key=fitness)
print('Delivery routes:', routes(best))
print(f'Total distance: {fitness(best):.2f} km')

print('Vehicle capacity: 5 units')
for i,r in enumerate(routes(best),1):
    load=sum(demand[c] for c in r)
    dist=sum(np.linalg.norm(cities[a]-cities[b]) for a,b in zip(r,r[1:]))
    print(f'Vehicle {i}: {r} | load {load}/5 | {dist:.2f} km')
print(f'Initial best distance: {initial:.2f} km')
print(f'Distance reduction: {(1-fitness(best)/initial)*100:.2f}%')
print('All capacity constraints satisfied:', all(sum(demand[c] for c in r)<=5 for r in routes(best)))
