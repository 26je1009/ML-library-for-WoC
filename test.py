import numpy as np
# from scipy import datasets
import sklearn
from sklearn import datasets
from KNN import KNN
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


# iris=load_iris()
# X,y=iris.data,iris.target
# X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=1234)



# clf=KNN(k=25)
# clf.fit(X_train,y_train)
# predictions=clf.predict(X_test)

# acc=np.sum(predictions==y_test)/len(y_test)
# print(f"Accuracy: {acc}")
# print(f"Predictions: {len(predictions)}")
# print(f"Actual: {len(y_test)}")

#linear regression
from linear import linear

X,y=datasets.make_regression(n_samples=1000,n_features=1,noise=20,random_state=1234)

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=1234)


clf=linear(lr=1,n=1000)
clf.fit(X_train,y_train)
predictions=clf.predict(X_test)
print(f" equation: y={clf.weights[0]}*x+{clf.bias}")
print(f"Mean Squared Error: {clf.msesore(y_test,predictions)}")

plt.scatter(X_test,y_test,color='red',label='Actual')
plt.plot(X_test,predictions,color='blue',label='Predicted')
plt.xlabel('X')
plt.ylabel('y')
plt.legend()
plt.show()


#POLYNOMIAL REGRESSION
# from poly import polyreg
# from poly_try import polyreg2

# X = np.random.uniform(-4, 4, size=(1000, 1))
# noise = np.random.normal(0,5, size=X.shape)
# y =  8 * X**2 + 3 * X + 3 + noise


# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)
# clf = polyreg(lr=0.01, n=1000, k=2)
# clf.fit(X_train, y_train)
# predictions = clf.predict(X_test)

# clf2 = polyreg2(lr=0.01, n=1000, k=2)
# clf2.fit(X_train, y_train)
# predictions2 = clf2.predict(X_test)


# # print(
# #     f"Equation: y = {clf.weights[2][0]:.2f}*x^3 + {clf.weights[1][0]:.2f}*x^2 + {clf.weights[0][0]:.2f}*x +"
# #     f" {clf.bias:.2f}"
# # )
# print(f"Mean Squared Error: {clf.msescore(y_test, predictions):.2f}")
# print(f"Mean Squared Error: {clf2.msescore(y_test, predictions2):.2f}")

# # Sort X_test so plt.plot draws a smooth curve instead of zig-zags
# sort_idx = np.argsort(X_test[:, 0])
# plt.scatter(X_test, y_test, color="red", alpha=0.5, label="Actual")
# plt.plot(
#     X_test[sort_idx],
#     predictions[sort_idx],
#     color="blue",
#     linewidth=1,
#     label="Predicted",
# )

# plt.plot(
#     X_test[sort_idx],
#     predictions2[sort_idx],
#     color="green",
#     linewidth=1,
#     label="Predicted2",
# )
# plt.xlabel("X")
# plt.ylabel("y")
# plt.legend()
# plt.show()



#logistic regression
# from logistic import logistic

# bc = datasets.load_breast_cancer()
# X, y = bc.data, bc.target

# X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1234)

# clf=logistic(lr=0.001,n=1000)
# clf.fit(X_train,y_train)
# predictions=clf.predict(X_test)

# print(f"Accuracy: {np.sum(predictions==y_test)/len(y_test)}")
# print(f"Predictions: {predictions}")
# print(f"Actual: {len(y_test)}")
# print(f"Weights: {clf.weights}")
# print(f"Bias: {clf.bias}")
# print(f'{np.shape(X_test)}')
# plt.scatter(X_test[:, 0], y_test, color="red", alpha=0.5, label="Actual")
# plt.scatter(X_test[:, 0], predictions, color="blue", alpha=0.5, label="Predicted")
# plt.xlabel("X")
# plt.ylabel("y")
# plt.legend()
# plt.show()