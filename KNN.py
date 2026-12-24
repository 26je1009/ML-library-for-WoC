import numpy as np
from collections import Counter as count
#new concept of majority lable


def dist(x1,x2):
    return np.sqrt(np.sum((x1-x2)**2))
class KNN:
    def __init__(self,k=3):
        self.k=k

    def fit(self,X,y):
        self.X_train=X
        self.y_train=y

    def _predict(self,x):
        dist_train=[dist(x,x_train) for x_train in self.X_train]

        index_k=np.argsort(dist_train)[:self.k]
        lable_k=[self.y_train[i] for i in index_k]
        majority=count(lable_k).most_common(1)
        return majority[0][0]
        


    def predict(self,X):
        pre_lable=[self._predict(x) for x in X]
        return np.array(pre_lable)

