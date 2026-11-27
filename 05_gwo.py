import numpy as np
from sklearn.datasets import load_iris
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
np.random.seed(42)
data = load_iris()
X,y = data.data,data.target

def accuracy(w):
    mask = w > .5
    if not mask.any(): return 0
    return cross_val_score(KNeighborsClassifier(3),
                           X[:,mask],y,cv=5).mean()

def fitness(w):
    return 1-accuracy(w)+.01*sum(w>.5)

wolves = np.random.rand(10,4)
best = min(wolves,key=fitness).copy()
for t in range(20):
    if t in (0, 10, 19):
        print(f"Before iteration {t+1:3}: best objective = {fitness(best):.4f}")
    leaders = np.array(sorted(wolves,key=fitness)[:3])
    a = 2-2*t/20
    for i in range(10):
        A = 2*a*np.random.rand(3,4)-a
        C = 2*np.random.rand(3,4)
        D = abs(C*leaders-wolves[i])
        wolves[i] = np.clip((leaders-A*D).mean(0),0,1)
    current = min(wolves,key=fitness)
    if fitness(current)<fitness(best): best=current.copy()
print('Selected features:')
for name,use in zip(data.feature_names,best>.5):
    if use: print(name)
print(f'CV accuracy: {accuracy(best)*100:.2f}%')

print('Dataset samples:', len(X))
print('Original features:', X.shape[1])
print('Selected features:', int(sum(best>.5)))
print('Feature mask:', (best>.5).astype(int).tolist())
print(f'All-feature CV accuracy: {accuracy(np.ones(4))*100:.2f}%')
print(f'Feature reduction: {(1-sum(best>.5)/4)*100:.1f}%')
print(f'Final objective: {fitness(best):.4f}')
