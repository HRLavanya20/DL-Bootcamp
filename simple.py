# importing dependency
import numpy as np  #for numerical operations
from sklearn.model_selection import train_test_split    # to divide the dataset into trained and test dataset
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#sample
#import dataset
#x=np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9]])
#print(x)
#print(x.shape)  #dimension (9,1) 9 rows 1 column

#y=np.array([1,2,3,4,5,6,7,8,9])
#print(y)
#print(y.shape)  

#end of sample


#import dataset
#x=number of hours studied
#y=pass(1) or fail(0)
x=np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]])
y=np.array([[0],[0],[0],[1],[1],[1],[1],[1],[1],[1]])

#split the data into train and test  (random split)
#train_test_split to split the data into train data and split data
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)  #x_train is 80% x, y_train is label training dataset
#random state is used to preserve same order, but why 42??
print(x_train)
print(x_train.shape)  # to print dimensions
print(y_test)
print(y_test.shape)


#train 
model=LogisticRegression() #object created for this class
model.fit(x_train,y_train.ravel())

#test/predict
y_pred=model.predict(x_test)

print(y_pred)
print(y_test)
#accuracy
print(accuracy_score(y_test,y_pred))

#make prediction on unseen data
hours=np.array([[7.5],[3.9],[50],[1]])
result=model.predict(hours)
for h,r in zip(hours,result):   #to iterate two arrays simultaneously
    print(f"if you study for {h} hours:{" pass " if r else " fail "}")