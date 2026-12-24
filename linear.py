
import numpy as np




class linear:
    def __init__(self, lr, n):
        self.lr = lr
        self.n = n
        self.weights = None
        self.bias = None

    def fit(self,X,y):
        n_sample=X.shape[0]
        n_features=X.shape[1]
        self.weights = np.zeros(n_features)
        self.bias = 0

        for _ in range(self.n):
            y_predict=np.dot(X,self.weights)+self.bias

            dw=(1/n_sample)*sum(np.dot(X.T,(y_predict-y)))
            db=(1/n_sample)*np.sum(y_predict-y)
            self.weights-=self.lr*dw
            self.bias-=self.lr*db


        
    def predict(self,X):
        y_predict=np.dot(X,self.weights)+self.bias
        return y_predict

    def weights(self):
        return self.weights
    def bias(self): 
        return self.bias

    def msesore(self,y,y_predict):
        mse=np.mean((y-y_predict)**2)
        return mse