import os
import random
import shutil

# Kaynak ve hedef klasörler
source_dir = "fotograflar"
target_dir = "mobilenet"

splits = {
    "egitim": 0.8,
    "gecerleme": 0.1,
    "test": 0.1
}

# Sınıfları dolaş
for class_name in os.listdir(source_dir):
    class_path = os.path.join(source_dir, class_name)

    if not os.path.isdir(class_path):
        continue

    images = os.listdir(class_path)
    random.shuffle(images)

    total = len(images)
    train_end = int(total * splits["egitim"])
    val_end = train_end + int(total * splits["gecerleme"])

    train_imgs = images[:train_end]
    val_imgs = images[train_end:val_end]
    test_imgs = images[val_end:]

    for split_name, img_list in zip(
        ["egitim", "gecerleme", "test"],
        [train_imgs, val_imgs, test_imgs]
    ):
        target_class_dir = os.path.join(
            target_dir, split_name, class_name.lower()
        )
        os.makedirs(target_class_dir, exist_ok=True)

        for img in img_list:
            src = os.path.join(class_path, img)
            dst = os.path.join(target_class_dir, img)
            shutil.copy(src, dst)

    print(f"{class_name}: {total} fotoğraf dağıtıldı")