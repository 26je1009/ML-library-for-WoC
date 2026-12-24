
import numpy as np

class logistic:
    def __init__(self,lr,n):
        self.lr=lr
        self.n=n
        self.weights=None
        self.bias=None

    def fit(self,X,y):
        n_sample=X.shape[0]
        n_features=X.shape[1]
        self.weights=np.zeros(n_features)
        self.bias=0

        for _ in range(self.n):
            linear=np.dot(X,self.weights)+self.bias
            y_predict=self.sigmoid(linear)
            dw=np.dot(X.T,(y_predict-y))/n_sample
            db=np.sum(y_predict-y)/n_sample

            self.weights-=self.lr*dw
            self.bias-=self.lr*db


    def sigmoid(self, x):
        x = np.clip(x, -500, 500)
        return 1 / (1 + np.exp(-x))


    def predict(self,X):
        linear=np.dot(X,self.weights)+self.bias
        y_predict=self.sigmoid(linear)
        y_predict_cls=[1 if i>0.5 else 0 for i in y_predict]
        return np.array(y_predict_cls)


   

    def weights(self):
        return self.weights
    def bias(self): 
        return self.bias

    