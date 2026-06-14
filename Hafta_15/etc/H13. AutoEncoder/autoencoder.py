# -*- coding: utf-8 -*-
"""autoencoder

## Giris

Bu örnek, MNIST veri kümesindeki gürültülü basamaklı görüntüleri temiz 
basamaklı görüntülerle eşleyen, görüntü gürültüsünü gidermek için derin 
evrişimli bir otomatik kodlayıcının nasıl uygulanacağını gösterir.

## Ayarlar
"""

import numpy as np
import matplotlib.pyplot as plt

from keras import layers
from keras.datasets import mnist
from keras.models import Model


def preprocess(array):
    """Sağlanan diziyi normalleştirir ve yeniden şekillendirir."""
    array = array.astype("float32") / 255.0
    array = np.reshape(array, (len(array), 28, 28, 1))
    return array


def noise(array):
    """Sağlanan dizideki her görüntüye rastgele gürültü ekler."""
    noise_factor = 0.4
    noisy_array = array + noise_factor * np.random.normal(
        loc=0.0, scale=1.0, size=array.shape
    )

    return np.clip(noisy_array, 0.0, 1.0)


def display(array1, array2):
    """Her diziden rastgele on görüntü görüntüler."""
    n = 10
    indices = np.random.randint(len(array1), size=n)
    images1 = array1[indices, :]
    images2 = array2[indices, :]

    plt.figure(figsize=(20, 4))
    for i, (image1, image2) in enumerate(zip(images1, images2)):
        ax = plt.subplot(2, n, i + 1)
        plt.imshow(image1.reshape(28, 28))
        plt.gray()
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

        ax = plt.subplot(2, n, i + 1 + n)
        plt.imshow(image2.reshape(28, 28))
        plt.gray()
        ax.get_xaxis().set_visible(False)
        ax.get_yaxis().set_visible(False)

    plt.show()

"""## Verileri hazırlayın"""

# Kodlama ve kod çözme için yalnızca veri kümesindeki görsellere 
# ihtiyacımız olduğundan etiketleri kullanmayacağız.
(train_data, _), (test_data, _) = mnist.load_data()

# Verileri normalleştirin ve yeniden şekillendirin
train_data = preprocess(train_data)
test_data = preprocess(test_data)

# Verilerin gürültü eklenmiş bir kopyasını oluşturun
noisy_train_data = noise(train_data)
noisy_test_data = noise(test_data)

# Eğitim verilerini ve bunun ek gürültülü bir versiyonunu görüntüleyin
display(train_data, noisy_train_data)

"""## Otomatik kodlayıcıyı oluşturun

Evrişimli otomatik kodlayıcımızı oluşturmak için İşlevsel API'yi kullanacağız.
"""

input = layers.Input(shape=(28, 28, 1))

# Encoder
x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(input)
x = layers.MaxPooling2D((2, 2), padding="same")(x)
x = layers.Conv2D(32, (3, 3), activation="relu", padding="same")(x)
x = layers.MaxPooling2D((2, 2), padding="same")(x)

# Decoder
x = layers.Conv2DTranspose(32, (3, 3), strides=2, activation="relu", padding="same")(x)
x = layers.Conv2DTranspose(32, (3, 3), strides=2, activation="relu", padding="same")(x)
x = layers.Conv2D(1, (3, 3), activation="sigmoid", padding="same")(x)

# Autoencoder
autoencoder = Model(input, x)
autoencoder.compile(optimizer="adam", loss="binary_crossentropy")
autoencoder.summary()

"""Artık otomatik kodlayıcımızı hem giriş verimiz hem de hedefimiz olarak
'train_data'yı kullanarak eğitebiliriz. Doğrulama verilerini aynı formatı 
kullanarak ayarladığımıza dikkat edin.
"""

autoencoder.fit(
    x=train_data,
    y=train_data,
    epochs=50,
    batch_size=128,
    shuffle=True,
    validation_data=(test_data, test_data),
)

"""Test veri setimizde tahminde bulunalım ve orijinal görüntüyü 
otomatik kodlayıcımızdan gelen tahminle birlikte görüntüleyelim.

Tahminlerin tamamen aynı olmasa da orijinal görsellere ne kadar 
yakın olduğuna dikkat edin.
"""

predictions = autoencoder.predict(test_data)
display(test_data, predictions)

"""Artık otomatik kodlayıcımızın çalıştığını bildiğimize göre, 
gürültülü verileri girdimiz ve temiz verileri hedefimiz olarak 
kullanarak onu yeniden eğitelim. Otomatik kodlayıcımızın 
görüntülerdeki gürültüyü nasıl gidereceğini öğrenmesini istiyoruz.
"""

autoencoder.fit(
    x=noisy_train_data,
    y=train_data,
    epochs=100,
    batch_size=128,
    shuffle=True,
    validation_data=(noisy_test_data, test_data),
)

"""Şimdi gürültülü verileri tahmin edelim ve otomatik kodlayıcımızın 
sonuçlarını görüntüleyelim.

Otomatik kodlayıcının giriş görüntülerindeki gürültüyü gidermede nasıl harika 
bir iş çıkardığına dikkat edin.
"""

predictions = autoencoder.predict(noisy_test_data)
display(noisy_test_data, predictions)