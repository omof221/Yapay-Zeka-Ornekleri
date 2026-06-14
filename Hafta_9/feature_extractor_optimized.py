import numpy as np
import os
import tensorflow as tf
from tensorflow.keras.applications.efficientnet import EfficientNetB0, preprocess_input
from tensorflow.keras.preprocessing import image
from sklearn.model_selection import train_test_split
from sklearn import svm, metrics

# 1. Model Yapılandırması
width, height = 224, 224
# 224, 224 boyutu rastgele değil — EfficientNetB0'ın eğitildiği standart giriş boyutu budur. Görüntüleri bu boyuta getireceğiz.

# include_top=False yaparak sınıflandırma kafasını atıyoruz, 
# pooling='avg' ile global average pooling katmanını alıyoruz (1280 boyutunda öznitelik).
base_model = EfficientNetB0(weights='imagenet', include_top=False, 
                            input_shape=(height, width, 3), pooling='avg')
#pooling='avg' → kesilen yerden çıkan çok boyutlu özellik haritasını global average pooling ile düzleştirip her görüntü için 1280 boyutlu tek bir vektör elde ediyoruz. #Yani her resim, 1280 sayıdan oluşan bir "parmak izine" dönüşüyor.

features = []
labels = []
data_path = 'DATASET/' # Klasör yapısı: DATASET/Sinif1, DATASET/Sinif2...
#Boş iki liste: features her resmin 1280'lik vektörünü, labels o resmin hangi sınıfa ait olduğunu (sayı olarak) tutacak. Klasör yapısının DATASET/Sinif1, DATASET/#Sinif2... şeklinde olması bekleniyor.


# 2. Öznitelik Çıkarımı Döngüsü
if not os.path.exists(data_path):
    print("Hata: DATASET dizini bulunamadı!")
else:
    subdirs = sorted(os.listdir(data_path))
    
    for idx, dirname in enumerate(subdirs):
#Burası dış döngü. subdirs listesindeki her klasör için bir tur döner. enumerate sayesinde her tura iki değer gelir: idx (0'dan başlayan sayaç) ve dirname (klasör adı). #İlk tur: idx=0, dirname='Armut'. İkinci tur: idx=1, dirname='Elma'. İşte idx doğrudan sınıf etiketi olur.

        dir_path = os.path.join(data_path, dirname)
#Dış döngünün içinde (daha girintili). 'DATASET/' ile klasör adını birleştirip tam yolu oluşturur, mesela 'DATASET/Armut'. os.path.join slash'ı doğru şekilde kendisi koyar.

        if not os.path.isdir(dir_path): continue
        #os.path.isdir(dir_path) → bu yolun gerçekten bir klasör olup olmadığına bakar. not ile: "eğer bu bir klasör değilse" (mesela yanlışlıkla atılmış bir dosyaysa), continue der. continue = "bu turu burada bitir, döngünün bir sonraki turuna geç". Yani klasör olmayan şeyler atlanır.

        filenames = os.listdir(dir_path)
        #O klasörün içindeki resim dosyalarının isimlerini listeler, mesela ['armut1.jpg', 'armut2.jpg']. Sonuç filenames'e atanır.

        print(f"İşleniyor: {dirname} ({len(filenames)} dosya)")
        #ekrana ilerleme bilgisi yazılır
        for fname in filenames:
          #Burası iç döngü. O klasördeki her resim dosyası için bir tur döner. fname her turda bir dosya adını tutar: önce 'armut1.jpg', sonra 'armut2.jpg'. 

            img_path = os.path.join(dir_path, fname)#Resmin tam yolunu oluşturur: 
            try:#"Şunları yapmayı dene." Eğer içerideki kod bir hata verirse (mesela bozuk resim), program çökmek yerine aşağıdaki except bloğuna atlar. Bir güvenlik ağı.
                # Görüntü yükleme ve ön işleme
                img = image.load_img(img_path, target_size=(height, width))#Resmi diskten okur ve aynı anda 224×224 boyutuna küçültür. Sonuç bir resim nesnesi olarak img'ye atanır.
                img_array = image.img_to_array(img)
                #Resmi sayılara çevirir. Şekli (224, 224, 3) olur: 224 satır, 224 sütun, ve her pikselde 3 renk değeri (Kırmızı, Yeşil, Mavi).

                img_array = np.expand_dims(img_array, axis=0)
                #Dizinin başına bir boyut ekler: (224, 224, 3) → (1, 224, 224, 3). Model tek resmi bile "1 resimlik yığın" formatında bekler; baştaki 1 budur.
                img_array = preprocess_input(img_array)

                # Model tahmini (Öznitelik vektörü)
                feature_vector = base_model.predict(img_array, verbose=0)
                #İşin kalbi: resmi modelden geçirir ve 1280'lik özellik vektörünü üretir. Çıkan şekil (1, 1280) olur. verbose=0 ise ekrana ilerleme çubuğu basılmasını engeller (yoksa her resimde gereksiz çıktı olurdu).

                features.append(feature_vector.flatten())
                #.flatten() → (1, 1280) şeklini (1280,)'e çevirir, yani sadece düz 1280 sayı bırakır. features.append(...) → bu vektörü features listesinin sonuna ekler.
                labels.append(idx)
            except Exception as e:
                print(f"Hata: {fname} işlenemedi. {e}")

# 3. Eğitim ve Test Setine Ayırma
X = np.array(features)
y = np.array(labels)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42, stratify=y
)

# 4. SVM Sınıflandırıcı
clf = svm.SVC(kernel='linear', probability=True)
clf.fit(X_train, y_train)

# 5. Performans Metrikleri
y_pred = clf.predict(X_test)

print("\n--- SONUÇLAR ---")
print(f"Doğruluk (Accuracy): {metrics.accuracy_score(y_test, y_pred):.4f}")
print(metrics.classification_report(y_test, y_pred))