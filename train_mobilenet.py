import tensorflow as tf

# --------------------
# Datasetler
# --------------------
train_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "mobilenet/egitim",
    image_size=(224, 224),
    batch_size=32
)

val_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "mobilenet/gecerleme",
    image_size=(224, 224),
    batch_size=32
)

test_ds = tf.keras.preprocessing.image_dataset_from_directory(
    "mobilenet/test",
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)

class_names = train_ds.class_names
num_classes = len(class_names)

print("Sınıflar:", class_names)

# --------------------
# MobileNet modeli
# --------------------
base_model = tf.keras.applications.MobileNetV2(
    input_shape=(224, 224, 3),
    include_top=False,
    weights="imagenet"
)

base_model.trainable = False  # Transfer learning

model = tf.keras.Sequential([
    tf.keras.layers.Rescaling(1./255),
    base_model,
    tf.keras.layers.GlobalAveragePooling2D(),
    tf.keras.layers.Dense(num_classes, activation="softmax")
])

# --------------------
# Compile
# --------------------
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=["accuracy"]
)

# --------------------
# Train
# --------------------
history = model.fit(
    train_ds,
    validation_data=val_ds,
    epochs=3
)

# --------------------
# Yüzde olarak doğruluklar
# --------------------
train_acc = history.history["accuracy"][-1] * 100
val_acc = history.history["val_accuracy"][-1] * 100

print(f"\nEğitim Doğruluğu: %{train_acc:.2f}")
print(f"Geçerleme Doğruluğu: %{val_acc:.2f}")

# --------------------
# Test doğruluğu (GERÇEK PERFORMANS)
# --------------------
test_loss, test_acc = model.evaluate(test_ds)
print(f"Test Doğruluğu: %{test_acc * 100:.2f}")

# --------------------
# Modeli kaydet
# --------------------
model.save("mobilenet_font_model.h5")
print("\nModel kaydedildi: mobilenet_font_model.h5")