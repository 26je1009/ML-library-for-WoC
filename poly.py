
import numpy as np



class polyreg:
    def __init__(self, lr, n,k):
        self.lr = lr
        self.n = n
        self.k = k
        # self.weights = {}
        self.weights = {}
        
        self.bias = None

    def power(self,X):
        return {i : X**i for i in range(1,self.k+1)}

    def fit(self,X,y):
        n_sample=X.shape[0]
        n_features=X.shape[1]
        X_powers = self.power(X)
        y=y.reshape(-1,1)
        self.bias = 0


        for i in range(1,self.k+1):
            self.weights[i]=np.zeros((n_features,1))
        

        for _ in range(self.n):
            
            y_predict= sum(np.dot(X_powers[i],self.weights[i]) for i in range(1,self.k+1)) + self.bias
            # error=y_predict-y
            for i in range(1,self.k+1):
                dw = (1/n_sample) * np.dot(X.T, (y_predict-y))                
                self.weights[i]-=self.lr*dw
            
            
            db=(1/n_sample)*np.sum(y_predict-y)
            self.bias-=self.lr*db


        
    def predict(self,X):
        X_powers = self.power(X)
        y_predict= sum([np.dot(X_powers[i],self.weights[i]) for i in range(1,self.k+1)])
        return y_predict

    def weights(self):
        return self.weights
    def bias(self): 
        return self.bias

    def msescore(self,y,y_predict):
        mse=np.mean((y.reshape(-1,1)-y_predict)**2)
        return mse