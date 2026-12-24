import numpy as np


class polyreg2:

  def __init__(self, lr=0.01, n=1000, k=2):
    self.lr = lr
    self.n = n
    self.k = k
    self.weights = None
    self.bias = None

  def _poly_features(self, X):
    # Creates columns [X^1, X^2, ..., X^k]
    return np.hstack([X**i for i in range(1, self.k + 1)])

  def fit(self, X, y):
    X_poly = self._poly_features(X)
    n_samples, n_features = X_poly.shape

    self.weights = np.zeros((n_features, 1))
    self.bias = 0
    y = y.reshape(-1, 1)

    for _ in range(self.n):
      y_predict = np.dot(X_poly, self.weights) + self.bias

      dw = (1 / n_samples) * np.dot(X_poly.T, (y_predict - y))
      db = (1 / n_samples) * np.sum(y_predict - y)

      self.weights -= self.lr * dw
      self.bias -= self.lr * db

  def predict(self, X):
    X_poly = self._poly_features(X)
    return np.dot(X_poly, self.weights) + self.bias

  def msescore(self, y, y_predict):
    return np.mean((y.reshape(-1, 1) - y_predict) ** 2)
