import numpy as np
import pandas as pd
import keras
import imageio.v2 as imageio
import cv2
import os
import tensorflow as tf
import tensorflow
import glob
from os import listdir
from sklearn import svm
from sklearn import metrics
import keras.utils as image
from tensorflow.python.keras import backend as K
from keras.applications.efficientnet import EfficientNetB0, preprocess_input as ppi_effb0
from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split

config = tf.compat.v1.ConfigProto(device_count={'GPU': 1, 'CPU': 5})
sess = tf.compat.v1.Session(config=config)
K.set_session(sess)
#Burada TensorFlow'a "1 GPU ve 5 CPU kullan" diyen bir donanım yapılandırması yapılıyor ve bir oturum (session) oluşturuluyor. Bu eski TensorFlow 1.x tarzı bir kullanım; o yüzden compat.v1 (uyumluluk modu) ile çağrılıyor. Modern TF2'de çoğunlukla gereksizdir ve etkisi sınırlı olabilir. Buradaki 'CPU': 5 ifadesi de "5 çekirdek" değil, "5 CPU cihazı" anlamına gelir (sık karıştırılan bir nokta). Kısacası: kodu çalıştırmak için şart olmayan, eski bir donanım ayarı.

width = 224
height = 224

modeleffb0 = EfficientNetB0(
    weights='imagenet', include_top=True, input_shape=(height, width, 3))

print(modeleffb0.summary())
print(modeleffb0.layers.count)
#Önceki versiyonda include_top=False, pooling='avg' vardı ve model her resmi 1280 boyutlu bir iç öznitelik vektörüne çeviriyordu. Burada ise include_top=True olduğu için modelin sınıflandırma kafası da dahil, yani model tam haliyle yükleniyor. Bunun sonucu: model artık her resim için 1000 sayı üretiyor — bunlar ImageNet'in 1000 sınıfına ait olasılık/skorlardır.
#Yani bu kodda "öznitelik" olarak kullanılan şey, resmin iç temsili değil, "bu resim ImageNet'teki 1000 nesneye ne kadar benziyor" bilgisidir. Bu da geçerli bir özellik temsili sayılır, sadece farklı (ve genelde 1280'lik iç temsil kadar ideal değil) bir tercihtir. Ayrıca include_top=True olduğunda giriş boyutu zorunlu olarak 224×224 olmalıdır (öyle de ayarlanmış).
#print(modeleffb0.summary()) model mimarisini ekrana basar. Ancak print(modeleffb0.layers.count) satırı muhtemelen istenileni yapmaz: .layers bir listedir, .count ise o listenin bir metodudur — ama parantezle çağrılmadığı için katman sayısını değil, metodun kendisini (garip bir <built-in method...> çıktısı) basar. Katman sayısını istiyorsanız doğrusu len(modeleffb0.layers) olurdu.






model_feature_list = []
data_label_list = []
model_feature_list_save = []

data_path = 'DATASET\\'
subdir = os.listdir(data_path)
counter = 0



for idx, dirname in enumerate(subdir):

    dir_path = data_path + dirname
    filenames = os.listdir(dir_path)
    print("\n")
    print(filenames)
    for i, fname in enumerate(filenames):#İç döngü. O klasördeki her resim dosyası için bir tur döner. 
        input_image = dir_path + '\\' + fname
        img = imageio.imread(input_image)#Resmi diskten okur. imageio resmi RGB sırasında ve orijinal boyutunda okur (henüz küçültme yok). Sonuç bir sayı dizisidir.

        img = cv2.resize(img, (width, height))#Resmi 224×224 boyutuna küçültür. (cv2.resize boyutu (genişlik, yükseklik) sırasıyla alır; ikisi de 224 olduğu için sıra burada fark etmez.) cv2 sadece boyutu değiştirir, renk sırasını bozmaz; yani resim hâlâ RGB.

  
        img_data = image.img_to_array(img)#Resmi modelin işleyebileceği bir dizi formatına (float32) çevirir. Şekli (224, 224, 3) olur: 224 satır × 224 sütun × 3 renk kanalı.

        img_data = np.expand_dims(img_data, axis=0)#Dizinin başına bir boyut ekler: (224, 224, 3) → (1, 224, 224, 3). Model tek resmi bile "1 resimlik yığın (tepsi)" formatında bekler; baştaki 1 budur.
        img_data = ppi_effb0(img_data)#EfficientNet'e özel ön işleme fonksiyonu. Hatırlarsan, EfficientNet'te bu fonksiyon pratikte hiçbir şey yapmaz (normalizasyon modelin içinde gömülü), ama alışkanlıkla yazılır.


        model_feature = modeleffb0.predict(img_data)#İşin kalbi: resmi modelden geçirir. Model include_top=True ile yüklendiği için çıktı 1000 sayıdır (ImageNet'in 1000 sınıfına ait skorlar), şekli (1, 1000).

        model_feature_np = np.array(model_feature)#Çıktıyı NumPy dizisine çevirir. (Aslında predict zaten NumPy dizisi döndürür, bu satır biraz gereksiz ama zararsız.)

        model_feature_np_save = np.insert(model_feature_np, 0, idx)#Bu satır vektörü düzleştirir ve başına etiketi (idx) ekler. Sonuç 1001 elemanlı bir dizi olur: [etiket, özellik1, özellik2, ..., özellik1000]. Bu, dosyaya kaydedildiğinde her satırın hem etiketini hem özelliklerini içeren "kayıt" versiyonudur.

        data_label_list.append(idx)#Bu resmin etiket numarasını data_label_list listesine ekler. Armut klasöründeysek 0 eklenir

        model_feature_list.append(model_feature_np.flatten())#.flatten() ile (1, 1000) şeklini düz (1000,) haline getirir ve model_feature_list listesine ekler. Bu, SVM'i eğitmek için kullanılacak asıl özellik listesidir (etiketsiz).


        model_feature_list_save.append(model_feature_np_save.flatten())#Etiketli 1001'lik versiyonu da model_feature_list_save listesine ekler. (Kaydetme amaçlı tutulan ayrı liste.)
        counter = counter + 1
        print("Islenen veri sayisi: ", counter)

#Kısaca akış şu: dış döngü her klasörü gezip etiket numarası verir, iç döngü o klasördeki her resmi imageio ile okur, cv2 ile 224×224'e küçültür, modelden geçirip 1000'lik skor vektörünü alır ve iki ayrı listeye ekler — biri etiketsiz (SVM için), biri etiketli (kayıt için). Her turda sayaç artıp ekrana basılır.
#Bir not: önceki versiyonun aksine burada try/except yok. Eğer bir resim gri tonlamalı veya 4 kanallı (RGBA) ise şekli (224, 224, 3) olmaz ve model hata verip döngü çöker. İstersen bu döngüye o korumayı ekleyen düzeltilmiş bir hali yazabilirim.






model_feature_list_np = np.array(model_feature_list)
#Döngüde doldurduğumuz model_feature_list listesini (içinde her resmin 1000'lik vektörü var) bir NumPy dizisine çevirir. Sonuç bir matris olur, şekli (resim_sayısı, 1000) — yani her satır bir resim, her sütun bir özellik. SVM'in X (girdi) verisi budur.

data_label_list_dikey = np.array(data_label_list).T

x_train, x_test, y_train, y_test = train_test_split(
    model_feature_list_np, data_label_list_dikey, test_size=0.3, random_state=0, stratify=data_label_list_dikey)

clf = svm.SVC(kernel='linear')
clf.fit(x_train, y_train)

print(str(clf.intercept_))
print(str(clf.coef_))

y_pred = clf.predict(x_test)

print("Accuracy: ", metrics.accuracy_score(y_test, y_pred))
print("Precision: ", metrics.precision_score(y_test, y_pred))
print("Recall: ", metrics.recall_score(y_test, y_pred))
print("F1-Score: ", metrics.f1_score(y_test, y_pred))
