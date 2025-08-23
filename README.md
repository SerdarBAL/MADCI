# MADCI: Military Aircraft Detection, Classification, and Information

## 📌 Project Overview

MADCI (**Military Aircraft Detection Classification and Information**) is a deep learning-based project designed to detect and classify various military aircraft models in images and videos. The system provides not only detection and classification but also integrates **information retrieval (TTS + Gemini)** to deliver real-time aircraft specifications and insights.

This project leverages **YOLOv8** for object detection, along with an interactive **video processing interface** that allows users to upload media, run detection, and embed TTS-generated briefings directly into output videos.

---

## 🔬 Model Architecture

The model is based on **YOLOv8**, which includes:

* **Backbone**: Convolutional layers, C2f modules, and SPPF (Spatial Pyramid Pooling - Fast) for feature extraction.
* **Neck**: Feature aggregation using concatenation, upsampling, and additional C2f layers.
* **Head**: Detection layers for bounding box regression, classification, and loss computation.

### Architecture Diagram

![YOLOv8 Architecture](./Network-architecture-diagram-of-YOLOv8n.png)

---

## 🎛️ User Interface

I developed a **custom UI** for processing videos:

* Upload **input video** and **YOLO weights (.pt)**
* Configure parameters: image size, confidence threshold, IoU threshold
* Select device (CPU/GPU)
* Integrate with **Gemini API** for aircraft specifications
* Enable **TTS embedding** into output video with options for audio mixing

### Example Interface

![YOLO Video Processor](./5c2f9a97-04ed-48cf-96b6-0767ad025673.png)

---

## 📊 Dataset

I used the **Military Aircraft Detection Dataset** from Kaggle: [Military Aircraft Detection Dataset](https://www.kaggle.com/datasets/a2015003713/militaryaircraftdetectiondataset/datas)

### Original Dataset

* **81 Classes**
* Examples include: A-10, F-16, F-22, B-2, C-130, MQ-9, Rafale, Su-57, U-2, TB-2, and many more.

### Reduced Dataset

Due to insufficient data in some categories, the dataset was reduced to **51 classes**. This ensured balanced training and reliable detection performance.

---

## 📸 Sample Outputs

### RQ-4 Global Hawk Detection

![RQ-4 Detection](./827093a3-dec2-4d8a-8802-f32abca06324.png)

### U-2 Detection

![U-2 Detection](./1e4d4c10-2fff-4bcf-9f42-1c5b00833469.png)

### F-16 Detection

![F-16 Detection](./74ab88d4-a2df-47b7-97cd-7f3b3a0c4287.png)

---

## ⚙️ Features

* Real-time **military aircraft detection** from images/videos
* Classification across **51 aircraft classes**
* **Information integration** using Gemini API (specifications, role, origin, etc.)
* **Text-to-Speech (TTS)** system for automatic video narration
* **Custom UI** for easy processing

---

## 🚀 Future Work

* Expand dataset to cover all **81 original classes**
* Improve detection accuracy on **low-visibility and overlapping aircraft**
* Add **multi-modal explanation system** (text + voice + external references)
* Deploy as a **web application** for wider accessibility

---

## 📂 Repository Structure

```
├── model/                  # YOLOv8 weights and configs
├── ui/                     # YOLO Video Processor interface
├── dataset/                # Preprocessed dataset (51 classes)
├── outputs/                # Sample detection results
├── Network-architecture-diagram-of-YOLOv8n.png
├── README.md               # Project documentation
```

---

## 👨‍💻 Author

**Serdar BAL**
Project Link: [MADCI GitHub Repository](https://github.com/SerdarBAL/MADCI)

---

## 📜 License

This project is released under the **MIT License**.
