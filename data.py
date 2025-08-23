import pandas as pd
import os
from PIL import Image
import shutil
import random
import yaml

# ========================
# KULLANICI AYARLARI
# ========================
data_dir = "D:/Serdar Bal/dataset"      # Hem CSV hem JPG'lerin olduğu klasör
dataset_dir = "D:/Serdar Bal/output"       # YOLO dataset çıkış klasörü
train_ratio = 0.8             # %80 train, %20 val

# ========================
# ÇIKTI KLASÖRLERİNİ OLUŞTURMA
# ========================
labels_dir = os.path.join(dataset_dir, "labels")
images_out_dir = os.path.join(dataset_dir, "images")

for split in ["train", "val"]:
    os.makedirs(os.path.join(labels_dir, split), exist_ok=True)
    os.makedirs(os.path.join(images_out_dir, split), exist_ok=True)

# ========================
# TÜM SINIFLARI TOPLAMA
# ========================
all_classes = set()
for file in os.listdir(data_dir):
    if file.endswith(".csv"):
        df = pd.read_csv(os.path.join(data_dir, file))
        all_classes.update(df['class'].unique())

classes = sorted(list(all_classes))
class_to_id = {c: i for i, c in enumerate(classes)}
print("Sınıf listesi:", class_to_id)

# ========================
# CSV → YOLO FORMAT DÖNÜŞÜMÜ
# ========================
image_label_pairs = []

for file in os.listdir(data_dir):
    if file.endswith(".csv"):
        img_name = os.path.splitext(file)[0] + ".jpg"
        img_path = os.path.join(data_dir, img_name)
        if not os.path.exists(img_path):
            print(f"Uyarı: {img_name} bulunamadı!")
            continue

        df = pd.read_csv(os.path.join(data_dir, file))
        img = Image.open(img_path)
        img_w, img_h = img.size

        label_content = ""
        for _, row in df.iterrows():
            xmin, ymin, xmax, ymax = row['xmin'], row['ymin'], row['xmax'], row['ymax']
            cls_id = class_to_id[row['class']]

            # YOLO formatına dönüştür
            x_center = ((xmin + xmax) / 2) / img_w
            y_center = ((ymin + ymax) / 2) / img_h
            width = (xmax - xmin) / img_w
            height = (ymax - ymin) / img_h

            label_content += f"{cls_id} {x_center} {y_center} {width} {height}\n"

        image_label_pairs.append((img_path, label_content))

# ========================
# TRAIN / VAL AYIRMA
# ========================
random.shuffle(image_label_pairs)
split_idx = int(len(image_label_pairs) * train_ratio)
train_data = image_label_pairs[:split_idx]
val_data = image_label_pairs[split_idx:]

# ========================
# DOSYALARI KOPYALA VE YAZMA
# ========================
for split_name, data in [("train", train_data), ("val", val_data)]:
    for img_path, label_content in data:
        img_name = os.path.basename(img_path)
        label_name = img_name.replace(".jpg", ".txt")

        shutil.copy(img_path, os.path.join(images_out_dir, split_name, img_name))
        with open(os.path.join(labels_dir, split_name, label_name), "w") as f:
            f.write(label_content)

print(" Dönüşüm ve veri ayırma tamamlandı.")

# ========================
# data.yaml OLUŞTUR
# ========================
yaml_path = os.path.join(dataset_dir, "data.yaml")
data_dict = {
    "path": dataset_dir,
    "train": "images/train",
    "val": "images/val",
    "nc": len(classes),
    "names": classes
}

with open(yaml_path, "w") as yaml_file:
    yaml.dump(data_dict, yaml_file)

print(f" data.yaml oluşturuldu: {yaml_path}")

