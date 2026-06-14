# Feature Selection with Univariate Statistical Tests
#Bu kod, Feature Selection (Özellik Seçimi) işlemi yapıyor. Amaç, veri setindeki en önemli özellikleri (feature) istatistiksel yöntemlerle seçmek.
from pandas import read_csv
from numpy import set_printoptions
from sklearn.feature_selection import SelectKBest
from sklearn.feature_selection import f_classif
# load data
filename = 'pima-indians-diabetes.csv'
names = ['preg', 'plas', 'pres', 'skin',
         'test', 'mass', 'pedi', 'age', 'class']

dataframe = read_csv(filename, names=names)
array = dataframe.values #DataFrame'i NumPy Dizisine Çevirme
X = array[:, 0:8]#Bütün satırlar     İlk 8 sütun
Y = array[:, 8]#Sadece: 8. sütun


# feature extraction
test = SelectKBest(score_func=f_classif, k=4)#Her özelliği puanla ve en iyi 4 özelliği seç
fit = test.fit(X, Y)#Burada SelectKBest: Her sütunu tek tek incele


# summarize scores
set_printoptions(precision=3)
print(fit.scores_)
features = fit.transform(X)
# summarize selected features
print(features[0:5, :])
