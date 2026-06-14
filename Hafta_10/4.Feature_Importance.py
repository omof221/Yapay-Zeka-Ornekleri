# Feature Importance with Extra Trees Classifier
from pandas import read_csv
from sklearn.ensemble import ExtraTreesClassifier
# load data
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"
names = ['preg', 'plas', 'pres', 'skin', 'test', 'mass', 'pedi', 'age', 'class']# veri sertindeki sütun isimleri tanımlnır 
dataframe = read_csv(url, names=names)#Veri setini internetten okur. sütün iismerini names listesinden alır
array = dataframe.values
X = array[:,0:8]
Y = array[:,8]
# feature extraction
model = ExtraTreesClassifier(n_estimators=10)#Model 10 adet karar ağacı (Decision Tree) oluşturacak.
model.fit(X, Y)
print(model.feature_importances_)