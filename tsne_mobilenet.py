import os
import random
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.models import Model
from tensorflow.keras.preprocessing import image
from sklearn.manifold import TSNE


# ==============================
# AYARLAR
# ==============================
BASE_DIR = "fotograflar"        # font klasörlerinin olduğu ana dizin
SAMPLES_PER_CLASS = 200     # her fonttan kaç görsel
IMG_SIZE = (224, 224)
RANDOM_STATE = 42


# ==============================
# DATASET'TEN RANDOM GÖRSEL SEÇ
# ==============================
def sample_images(base_dir, samples_per_class):
    image_paths = []
    labels = []

    class_names = sorted([
        d for d in os.listdir(base_dir)
        if os.path.isdir(os.path.join(base_dir, d))
    ])

    for idx, cls in enumerate(class_names):
        cls_path = os.path.join(base_dir, cls)
        images = os.listdir(cls_path)

        if len(images) < samples_per_class:
            raise ValueError(f"{cls} klasöründe yeterli görsel yok")

        selected = random.sample(images, samples_per_class)

        for img in selected:
            image_paths.append(os.path.join(cls_path, img))
            labels.append(idx)

    return image_paths, np.array(labels), class_names


# ==============================
# FEATURE EXTRACTION
# ==============================
def extract_features(model, image_paths):
    features = []

    for path in image_paths:
        img = image.load_img(path, target_size=IMG_SIZE)
        x = image.img_to_array(img)
        x = x / 255.0
        x = np.expand_dims(x, axis=0)

        feat = model.predict(x, verbose=0)
        features.append(feat[0])

    return np.array(features)


# ==============================
# ANA AKIŞ
# ==============================
if __name__ == "__main__":

    random.seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)
    tf.random.set_seed(RANDOM_STATE)

    print("Görseller seçiliyor...")
    image_paths, labels, class_names = sample_images(
        BASE_DIR, SAMPLES_PER_CLASS
    )

    print(" MobileNet feature extractor yükleniyor...")
    base_model = MobileNetV2(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3)
    )

    feature_extractor = Model(
        inputs=base_model.input,
        outputs=tf.keras.layers.GlobalAveragePooling2D()(base_model.output)
    )

    print("Feature'lar çıkarılıyor...")
    features = extract_features(feature_extractor, image_paths)

    print(" t-SNE hesaplanıyor...")
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        learning_rate=200,
        random_state=RANDOM_STATE
    )

    X_tsne = tsne.fit_transform(features)

    print(" Grafik çiziliyor...")
    colors = ["red", "blue", "green", "purple", "orange"]

    plt.figure(figsize=(10, 8))

    for i, cls in enumerate(class_names):
        idxs = labels == i
        plt.scatter(
            X_tsne[idxs, 0],
            X_tsne[idxs, 1],
            c=colors[i],
            label=cls,
            alpha=0.7
        )

    plt.legend()
    plt.title("t-SNE Font Visualization (MobileNet Features)")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.grid(True)
    plt.show()

    print("✅ Bitti.")