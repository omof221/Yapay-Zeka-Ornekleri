# Feature Extraction with PCA
import numpy
from pandas import read_csv
from sklearn.decomposition import PCA
# load data
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"
names = ['preg', 'plas', 'pres', 'skin', 'test', 'mass', 'pedi', 'age', 'class']
dataframe = read_csv(url, names=names)#Veri setini internetten okur. sütün iismlerini names listesinden alır 
array = dataframe.values# dataframiş numpy dizisine dönüştürür 
X = array[:,0:8]# tüm satırları al ilk 8 sütünü seç 
Y = array[:,8]#tüm satrıları al 8. sütünü seç 
# feature extraction
pca = PCA(n_components=3)#pca nesnesi oluştur 8 özelliği 3 özelliğe dönüştür
fit = pca.fit(X)#pca modelini veriler üzerinde eğitir
# summarize components
print("Explained Variance: %s" % fit.explained_variance_ratio_)
print(fit.components_)