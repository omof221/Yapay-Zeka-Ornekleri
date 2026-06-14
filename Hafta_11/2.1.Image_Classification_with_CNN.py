# Importing all necessary libraries
from tensorflow.keras.preprocessing.image import ImageDataGenerator
# from keras.preprocessing.image import
from keras.models import Sequential
from keras.layers import Conv2D, MaxPooling2D
from keras.layers import Activation, Dropout, Flatten, Dense
from keras import backend as K

img_width, img_height = 224, 224#👉 Tüm resimler 224x224 boyutuna getirilecek.

train_data_dir = 'DATASET/train'
validation_data_dir = 'DATASET/test'
nb_train_samples = 14
nb_validation_samples = 6
epochs = 10# veri 10 kez modelden geçirilecek
batch_size = 16 #model 16 resimle bir anda çalışır

if K.image_data_format() == 'channels_first':
    input_shape = (3, img_width, img_height)
else:
    input_shape = (img_width, img_height, 3)
# yukarıdaki kısım resimin formatının nasıl olduğunu kontrol eder 
model = Sequential()                                   #👉 Boş model başlatılıyor
model.add(Conv2D(32, (2, 2), input_shape=input_shape)) #32 tane filtre ile özellik çıkarır
model.add(Activation('relu'))                          #negatifleri siler, öğrenmeyi hızlandırır
model.add(MaxPooling2D(pool_size=(2, 2)))             #resmi küçültür burada amaç resimde ne var onu öğrenmek 


model.add(Conv2D(32, (2, 2))) # daha derin özellikler çıkarmak için ikinci bir konvolüsyon katmanıeklenir
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))


model.add(Conv2D(64, (2, 2)))
model.add(Activation('relu'))
model.add(MaxPooling2D(pool_size=(2, 2)))


model.add(Flatten())#👉 2D görüntüyü 1D listeye çevirir
model.add(Dense(64))#64 nöronlu bir katman ekler
model.add(Activation('relu')) #Öğrenilen özellikleri yorumlar
model.add(Dropout(0.5))       #%50 nöronu rastgele kapatır
model.add(Dense(1))
model.add(Activation('sigmoid'))# 1 nörön ile çıktı oluışturulur, sigmoid fonksiyonu 0 ile 1 arasında değer verir

model.compile(loss='binary_crossentropy',#2 sınıflı problem için hata ölçümü
              optimizer='rmsprop',#→ öğrenme algoritması
              metrics=['accuracy'])

train_datagen = ImageDataGenerator(
    rescale=1. / 255,#0–255 → 0–1 arası yapar
    shear_range=0.2,#resmi eğme 
    zoom_range=0.2, #yakınlaştırma
    horizontal_flip=True)#sağ sola çevirme 

test_datagen = ImageDataGenerator(rescale=1. / 255)#Sadece normalize edilir, değiştirilmez

train_generator = train_datagen.flow_from_directory(#veri yüklenir ve artırılır
    train_data_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode='binary')

validation_generator = test_datagen.flow_from_directory(
    validation_data_dir,
    target_size=(img_width, img_height),
    batch_size=batch_size,
    class_mode='binary')

model
model.fit(
    train_generator,
    steps_per_epoch=nb_train_samples // batch_size,
    epochs=epochs,
    validation_data=validation_generator,
    validation_steps=nb_validation_samples // batch_size)

model.save_weights('model_saved.weights.h5')
#Basit açıklama:
#Model veriyi görerek öğrenir
#Her epoch = tüm veriyi 1 kez görme

#📌 steps_per_epoch:

#“1 epoch’ta kaç batch çalışacak?”