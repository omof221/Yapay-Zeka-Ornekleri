from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from transformers import TrainingArguments, Trainer
import numpy as np
import evaluate
import torch
import os

# 1. Veri Setini Yükleyelim (IMDb Film Yorumları)
dataset = load_dataset("imdb")

# Küçük bir subset alalım (hızlı eğitim için)
small_train_dataset = dataset["train"].shuffle(seed=42).select(range(3000))
small_test_dataset = dataset["test"].shuffle(seed=42).select(range(1000))
#Tüm veri çok büyük ve eğitim uzun sürer, o yüzden küçük bir parça alınır. .shuffle(seed=42) veriyi karıştırır (seed=42 her seferinde aynı karışımı verir, tekrarlanabilir olsun diye). .select(range(3000)) ilk 3000 örneği alır (test için 1000).






# 2. Tokenizer ve Model Yükleme
tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased")
model = AutoModelForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2)

# 3. Veriyi Tokenize Etme


def tokenize_function(example):
    return tokenizer(example["text"], padding="max_length", truncation=True)


train_dataset = small_train_dataset.map(tokenize_function, batched=True)
test_dataset = small_test_dataset.map(tokenize_function, batched=True)

# os.makedirs("./results", exist_ok=True)

# Eğer results adında dosya varsa sil
if os.path.exists("results") and not os.path.isdir("results"):
    print("'results' bir dosya! Siliniyor...")
    os.remove("results")

# Klasörü oluştur
os.makedirs("results", exist_ok=True)


# 4. Eğitim Argümanları
training_args = TrainingArguments(
    output_dir="./model_results",
    eval_strategy="epoch",
    learning_rate=2e-5,
    per_device_train_batch_size=16,
    per_device_eval_batch_size=16,
    num_train_epochs=3,
    weight_decay=0.01,
    push_to_hub=False,
)

# 5. Değerlendirme Metrikleri
eval_metric = evaluate.load("accuracy")


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return eval_metric.compute(predictions=predictions, references=labels)


# 6. Trainer Nesnesi
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_dataset,
    eval_dataset=test_dataset,
    compute_metrics=compute_metrics,
)

# 7. Modeli Eğitme
trainer.train()

# 8. Modeli Değerlendirme
results = trainer.evaluate()
print(f"Test Accuracy: {results['eval_accuracy']:.4f}")

# Ekstra: GPU kontrolü
if torch.cuda.is_available():
    print("GPU kullanılacak.")
else:
    print("CPU kullanılacak.")
