import os

base_dir = "fotograflar"

for class_name in os.listdir(base_dir):
    class_path = os.path.join(base_dir, class_name)

    if not os.path.isdir(class_path):
        continue

    count = len(os.listdir(class_path))
    print(f"{class_name}: {count} görüntü")