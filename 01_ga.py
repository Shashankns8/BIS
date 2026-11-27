import numpy as np
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
np.random.seed(42)
data = load_iris()
X, y = data.data, data.target

def accuracy(g):
    if not g.any(): return 0
    return cross_val_score(KNeighborsClassifier(3),
                           X[:, g == 1], y, cv=5).mean()

def fitness(g):
    return accuracy(g) - 0.01 * sum(g)

pop = np.random.randint(0, 2, (10, 4))
for _ in range(20):
    if _ in (0, 10, 19):
        print(f"Before iteration {_+1:3}: best objective = {max(map(fitness,pop)):.4f}")
    parents = sorted(pop, key=fitness, reverse=True)[:5]
    new = [parents[0].copy()]
    while len(new) < 10:
        a, b = np.random.randint(5, size=2)
        child = np.r_[parents[a][:2], parents[b][2:]]
        if np.random.rand() < 0.1:
            i = np.random.randint(4)
            child[i] = 1 - child[i]
        new.append(child)
    pop = new
best = max(pop, key=fitness)
print('Selected features:')
for name, use in zip(data.feature_names, best):
    if use: print(name)
print(f'CV accuracy: {accuracy(best)*100:.2f}%')

print('Dataset samples:', len(X))
print('Original features:', X.shape[1])
print('Selected feature count:', sum(best))
print('Feature mask:', best.tolist())
print(f'All-feature CV accuracy: {accuracy(np.ones(4))*100:.2f}%')
print(f'Feature reduction: {(1-sum(best)/4)*100:.1f}%')
print(f'Final fitness: {fitness(best):.4f}')
