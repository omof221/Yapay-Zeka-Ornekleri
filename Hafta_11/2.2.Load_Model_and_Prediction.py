from keras.models import load_model
from keras.preprocessing.image import load_img
from keras.preprocessing.image import img_to_array
from keras.applications.vgg16 import preprocess_input
from keras.applications.vgg16 import decode_predictions
from keras.applications.vgg16 import VGG16
import numpy as np

from keras.models import load_model

model = load_model('model_saved.weights.h5')

image = load_img('DATASET/test/Ordu/Ordu 8.jpg', target_size=(224, 224))
img = np.array(image)
img = img / 255.0
img = img.reshape(1, 224, 224, 3)
label = model.predict(img)
print("Predicted Class (0 - Giresun , 1- Ordu): ", label[0][0])
#Bu kod, önceden eğitilmiş CNN modelini yükleyip tek bir görsel üzerinde tahmin (prediction) yapıyor. Yani eğitim kısmı değil, modeli kullanma (inference) kısmı.