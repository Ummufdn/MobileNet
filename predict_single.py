import tensorflow as tf
import numpy as np
from tensorflow.keras.preprocessing import image

# modeli yükle
model = tf.keras.models.load_model("mobilenet_font_model.h5")

class_names = ['arial', 'roboto', 'tahoma', 'times new roman', 'verdana']

# test edilecek görsel
img_path = "test_images/ornek.png"

img = image.load_img(img_path, target_size=(224, 224))
img_array = image.img_to_array(img)
img_array = tf.expand_dims(img_array, axis=0)

# MODEL ZATEN normalize ediyor
predictions = model.predict(img_array)[0]

for i, cls in enumerate(class_names):
    print(f"{cls}: %{predictions[i]*100:.2f}")

predicted_index = np.argmax(predictions)
print("\nTahmin:", class_names[predicted_index])