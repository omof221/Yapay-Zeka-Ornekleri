from transformers import pipeline
import torch

# Hugging Face pipeline ile hazır bir metin sınıflandırma modeli kullanıyoruz

#Bu, 14. haftanın 1. kısmı: hazır bir modelle metnin olumlu mu olumsuz mu olduğunu bulan kod


classifier = pipeline("text-classification", model="distilbert-base-uncased-finetuned-sst-2-english")
#Hazır bir metin sınıflandırma modeli yükler

# Test için birkaç örnek metin
test_texts = [
    "I love this movie. It was fantastic!",
    "The food was awful and the service was terrible.",
    "It's an average product, nothing special.",
    "What a wonderful experience! Highly recommended.",
    "I'm extremely disappointed with the quality."
]

# Her bir metni sınıflandıralım
for text in test_texts:#Listedeki her cümle için bir tur döner.
    result = classifier(text)[0]
    print(f"Metin: {text}")#Önce cümleyi yazar. Sonra tahmini yazar
    print(f"Tahmin: {result['label']} - Güven: {result['score']:.4f}\n")

# Ekstra: GPU varsa kullanımı sağlamak için ayar
if torch.cuda.is_available():
    classifier.device = 0
    print("GPU kullanılacak.")
else:
    print("CPU kullanılacak.")
