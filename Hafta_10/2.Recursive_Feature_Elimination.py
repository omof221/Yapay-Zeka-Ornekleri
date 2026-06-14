# Feature Extraction with RFE
from pandas import read_csv
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
# load data
url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.csv"# veri setini internetten çekiyoruz
names = ['preg', 'plas', 'pres', 'skin',
         'test', 'mass', 'pedi', 'age', 'class']
dataframe = read_csv(url, names=names) #URL'deki CSV dosyasını okur.
array = dataframe.values               #DataFrame'i NumPy dizisine dönüştürür. /Tüm verileri matris şeklinde elde eder.
X = array[:, 0:8]#Tüm satırları (:) alır. -0 ile 7 arasındaki sütunları seçer.
Y = array[:, 8] #Tüm satırları alır. -Sadece 8. sütunu (class) seçer.
# feature extraction
model = LogisticRegression(solver='lbfgs')#Logistic Regression modeli oluşturur.-solver='lbfgs' optimizasyon algoritmasını belirtir.
rfe = RFE(model)#Logistic Regression modelini kullanarak bir RFE nesnesi oluşturur. --Varsayılan olarak özelliklerin yarısını seçer.
fit = rfe.fit(X, Y)#RFE algoritmasını çalıştırır. model verileri üzerinden eğitir 
print("Num Features: %d" % fit.n_features_)
print("Selected Features: %s" % fit.support_)
print("Feature Ranking: %s" % fit.ranking_)
