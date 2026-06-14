import numpy as np
import matplotlib.pyplot as plt

from keras import layers
from keras.datasets import mnist
from keras.models import Model


def preprocess(array):
    array = array.astype("float32") / 255.0
    array = np.reshape(array, (len(array), 28, 28, 1))
    return array
#Görüntülerdeki piksel değerleri 0 ile 255 arasındadır. Burada 255'e bölünerek bu değerler 0 ile 1 arasına çekiliyor (sinir ağları küçük ondalıklı sayılarla daha iyi çalışır). Sonra reshape ile her görüntü (28, 28, 1) şekline sokuluyor: 28x28 piksel ve 1 renk kanalı (gri tonlama). Conv2D katmanları girdiyi bu formatta bekliyor.



def noise(array):
    noise_factor = 0.4
    noisy_array = array + noise_factor * \
        np.random.normal(loc=0.0, scale=1.0, size=array.shape)
    return np.clip(noisy_array, 0.0, 1.0)
#Görüntülere kasıtlı olarak "kar/parazit" ekleyen kısım. np.random.normal rastgele sayılar üretiyor, noise_factor (0.4) bu gürültünün ne kadar güçlü olacağını belirliyor. Bu rastgele sayılar görüntüye eklenince görüntü bozuk görünür. np.clip ise sonuçta 0'ın altına veya 1'in üstüne taşan değerleri tekrar 0–1 aralığına sıkıştırır.
 



def display(array1, array2):#İki görüntü dizisini alıp karşılaştırmalı gösteren fonksiyon.
    n = 10# 10 görüntü gösterilecek 
    indices = np.random.randint(len(array1), size=n)# diziden rastgele 10 adet sıra numarası seçilir. Bu numaralar hangi görüntülerin gösterileceğini belirler.
    images1 = array1[indices, :]
    images2 = array2[indices, :]

    plt.figure(figsize=(20, 4))#20 birim geniş, 4 birim yüksek boş bir çizim alanı açar.


    for i, (image1, image2) in enumerate(zip(images1, images2)):
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(image1.reshape(28, 28))#Görüntüyü tekrar 28x28 yapıp ekrana basar (çizim için 4 boyut yerine 2 boyut yeter).
        plt.gray()                         #Görüntüyü gri tonlamada gösterir.
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        ax = plt.subplot(2, n, i + 1 + n)#aynı işlemleri 2. görüntü için alt satırda yapar.
        plt.imshow(image2.reshape(28, 28))
        plt.gray()
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

    plt.show()

# Verileri Hazırla


(train_data, _), (test_data, _) = mnist.load_data()

train_data = preprocess(train_data)
test_data = preprocess(test_data)

noisy_train_data = noise(train_data)
noisy_test_data = noise(test_data)#noise fonksiyonuyla iki verinin de gürültülü kopyalarını üretir.

display(train_data, noisy_train_data)#Temiz görüntülerle gürültülü görüntüleri yan yana gösterir.

# Oto Kodlayıcıyı oluştur

input = layers.Input(shape=(28, 28, 1))#Modelin başlangıç noktası. 28x28 piksel, 1 kanallı bir görüntü bekleyeceğini söyler.


# Encoder/Kodlayıcı
x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(input)
#İlk konvolüsyon katmanı. 32 filtre, her biri 3x3'lük pencereyle görüntüyü tarayıp desen/özellik çıkarır. relu negatif sonuçları sıfırlar. padding="same" boyutu korur. (input) ise girişin bu katmana bağlandığını gösterir.
x = layers.MaxPooling2D((2, 2), padding="same")(x)
#Görüntüyü küçültür. Her 2x2 bölgeden en büyük değeri alır, böylece boyut yarıya iner (28x28 → 14x14).
x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
İkinci konvolüsyon katmanı, öncekiyle aynı mantık. Daha derin özellikler çıkarır.

x = layers.MaxPooling2D((2, 2), padding="same")(x)
#Bir kez daha küçültür (14x14 → 7x7). Encoder burada bitti; görüntü artık sıkıştırılmış halde.


# Decoder/Kod Çözücü
x = layers.Conv2DTranspose(32, (3, 3), strides=2,
                           activation="relu", padding="same")(x)
#Konvolüsyonun tersi: görüntüyü büyütür. strides=2 boyutu iki katına çıkarır (7x7 → 14x14).

x = layers.Conv2DTranspose(32, (3, 3), strides=2,
                           activation="relu", padding="same")(x)
#Aynı işlemi tekrar yapar, görüntü orijinal boyutuna döner (14x14 → 28x28).

x = layers.Conv2D(1, (3, 3), activation="sigmoid", padding="same")(x)
#Son katman. 1 filtre kullanır, yani tek kanallı (gri) çıktı üretir. sigmoid ise değerleri 0–1 arasına oturtur — tam da piksel değeri için uygun.

# Autoencoder/Oto Kodlayıcı
autoencoder = Model(input, x)#Baştaki input ile sondaki x'i birbirine bağlayıp tüm ağı tek bir model haline getirir.
autoencoder.compile(optimizer="adam", loss="binary_crossentropy")#Modeli eğitime hazırlar. adam ağırlıkları güncelleyen yöntem, binary_crossentropy ise üretilen görüntüyle gerçek görüntü arasındaki farkı ölçen kayıp fonksiyonu.

autoencoder.summary()#Modelin katman katman yapısını tablo halinde ekrana yazdırır.


# Oto Kodlayıcıyı egitime basla
autoencoder.fit(
    x=train_data,
    y=train_data,
    epochs=50,#Tüm veri 50 kez baştan sona işlenecek.
    batch_size=128, #Her adımda 128 görüntü bir arada işlenir.
    shuffle=True,
    validation_data=(test_data, test_data),
)

predictions = autoencoder.predict(test_data)
display(test_data, predictions)

# Oto Kodlayıcıyının gürültülü veriyi nasıl temizleyecegini ögrenmesi icin egitime basla
autoencoder.fit(
    x=noisy_train_data,
    y=train_data,
    epochs=100,
    batch_size=128,
    shuffle=True,
    validation_data=(noisy_test_data, test_data),
)

predictions = autoencoder.predict(noisy_test_data)
display(noisy_test_data, predictions)
