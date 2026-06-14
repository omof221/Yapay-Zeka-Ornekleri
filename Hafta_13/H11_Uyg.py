import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from keras.models import Sequential
from keras.layers import Embedding, LSTM, GRU, Dense
from keras.preprocessing.sequence import pad_sequences

# Parametreler
num_words = 20000      # En sık geçen 20.000 kelime
maxlen = 200           # Yorum uzunluğu

# IMDb veri setini yükle
(x_train, y_train), (x_test, y_test) = keras.datasets.imdb.load_data(num_words=num_words)

# Dizi uzunluklarını sabitle
x_train = pad_sequences(x_train, maxlen=maxlen)
x_test = pad_sequences(x_test,   maxlen=maxlen)
#Her yorumun uzunluğu farklıdır ama sinir ağı sabit boyut ister. Bu satır hepsini 200'e sabitler: 200'den kısa olanların başına 0 ekler, uzun olanları keser.



print(f"Train shape: {x_train.shape}, Test shape: {x_test.shape}")#Verinin boyutunu ekrana yazar (kaç yorum × 200 kelime).


# LSTM Modeli
model_lstm = Sequential()#Boş bir model başlatır; katmanlar sırayla buna eklenecek.
model_lstm.add(Embedding(input_dim=num_words, output_dim=128))#Embedding katmanı: her kelime sayısını, kelimeler arası anlamsal ilişkiyi temsil eden 128 boyutlu bir vektöre çevirir. Yani kelimeler artık birbirleriyle bağlantılı sayılara dönüşür.
model_lstm.add(LSTM(64))#LSTM katmanı (64 nöron): cümledeki kelime sırasını ve bağlamı hatırlar. Uzun vadeli bağımlılıkları öğrenmede başarılı bir RNN türüdür.
model_lstm.add(Dense(1, activation='sigmoid'))#Son katman tek bir çıktı üretir. sigmoid değeri 0–1 arasına sıkıştırır (0'a yakın = olumsuz, 1'e yakın = olumlu).

model_lstm.compile(loss='binary_crossentropy',
                   optimizer='adam', metrics=['accuracy'])

print("\nLSTM Model Eğitimi Başlıyor...\n")
history_lstm = model_lstm.fit(
    x_train, y_train, epochs=3, batch_size=128, validation_split=0.2)
#LSTM modelini eğitir. epochs=3 veri 3 kez geçer, batch_size=128 her adımda 128 yorum işlenir, validation_split=0.2 eğitim verisinin %20'sini doğrulama için ayırır (bu kısım eğitimde kullanılmaz, sadece kontrol için). history_lstm her epoch'taki başarıyı saklar.



# GRU Modeli
model_gru = Sequential()
model_gru.add(Embedding(input_dim=num_words, output_dim=128))
model_gru.add(GRU(64))
model_gru.add(Dense(1, activation='sigmoid'))

model_gru.compile(loss='binary_crossentropy',#binary_crossentropy 2 sınıflı problemin hata ölçüsü
                  optimizer='adam', metrics=['accuracy'])

print("\nGRU Model Eğitimi Başlıyor...\n")
history_gru = model_gru.fit(
    x_train, y_train, epochs=3, batch_size=128, validation_split=0.2)
#Tamamen aynı yapı, sadece LSTM yerine GRU var. GRU, LSTM'in daha basit ve genelde daha hızlı eğitilen versiyonudur. Aynı ayarlarla derlenip eğitilir; amaç iki modeli birebir aynı koşullarda karşılaştırmak.







# Değerlendirme
loss_lstm, acc_lstm = model_lstm.evaluate(x_test, y_test)
loss_gru, acc_gru = model_gru.evaluate(x_test, y_test)

print(f"\nLSTM Test Accuracy: {acc_lstm:.4f}")
print(f"GRU Test Accuracy: {acc_gru:.4f}")

# Doğruluk grafiği çizimi


def plot_history(histories, titles):
    plt.figure(figsize=(12, 5))

    for i, history in enumerate(histories):
        plt.plot(history.history['val_accuracy'], label=f'{titles[i]} Val Acc')

    plt.title('Model Validation Accuracy per Epoch')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(True)
    plt.show()


plot_history([history_lstm, history_gru], ['LSTM', 'GRU'])
V