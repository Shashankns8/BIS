import random
random.seed(42)
X = [10,15,20,25,30]
Y = [20,30,40,50,60]  # artificial training data

def gene():
    return [random.choice(['+','-','*']),random.randint(1,5)]

def express(g,x):
    op,c = g
    if op=='+': return x+c
    if op=='-': return x-c
    return x*c

def fitness(g):
    return sum((express(g,x)-y)**2 for x,y in zip(X,Y))

pop = [gene() for _ in range(20)]
for _ in range(50):
    if _ in (0, 25, 49):
        print(f"Before iteration {_+1:3}: best objective = {min(map(fitness,pop)):.4f}")
    parents = sorted(pop,key=fitness)[:10]
    new = [parents[0].copy()]
    while len(new)<20:
        a,b = random.sample(parents,2)
        child = [a[0],b[1]]
        if random.random()<.1: child=gene()
        new.append(child)
    pop = new
best = min(pop,key=fitness)
print('Expression: x',best[0],best[1])
print('Example prediction:',express(best,35),'MPa')
print('Training squared error:',fitness(best))

print('Synthetic training data (not paper data)')
print('Input   Actual   Predicted   Error')
for x,y in zip(X,Y):
    pred=express(best,x)
    print(f'{x:5} {y:8} {pred:11} {abs(pred-y):7}')
print(f'Mean absolute error: {sum(abs(express(best,x)-y) for x,y in zip(X,Y))/len(X):.2f}')
print(f'RMSE: {(fitness(best)/len(X))**.5:.2f}')
print('Illustrative prediction only; not a validated concrete model.')
