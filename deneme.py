from ultralytics import YOLO

"""if __name__ == "__main__":
    model = YOLO("yolov8n.pt")
    model.train(
        data="D:/Serdar Bal/output/data.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        device=0,
        workers=0  # Windows'ta multiprocessing sorununu azaltır trained my data
    )"""


"""# Detection için eğittiğin modeli yükle
model = YOLO("C:/Users/visea/runs/detect/train29/weights/best.pt")

# Görsellerde nesne tespiti yap
results = model.predict(
    source="image.png", 
    imgsz=640,
    conf=0.25  # eşik
)

# Kutulu görselleri açmak için
for r in results:
    r.show()   # OpenCV penceresinde gösterir"""
import cv2
import time
import math
from collections import Counter
from ultralytics import YOLO

# =========================
# AYARLAR
# =========================
VIDEO_IN  = r"tb2.mp4"
VIDEO_OUT = r"C:\Users\visea\Desktop\output13.mp4"
WEIGHTS   = r"C:\Users\visea\runs\detect\train29\weights\best.pt bunu sadece modeli test etmek için yaptım "

IMG_SIZE  = 640
CONF_THR  = 0.5 #modelimin iyi olan rateleri alması diğerleri elemesi için thresehold verdim 
IOU_THR   = 0.45
DEVICE    = 0          # 0 -> CUDA:0, "cpu" da yazılabilir
SHOW_WIN  = False

# =========================
# MODEL
# =========================
model = YOLO(WEIGHTS)
# names bazen dict, bazen list olabilir -> sağlam al
names = getattr(model.model, "names", None) or getattr(model, "names", {})
def id2name(cls_id: int) -> str:
    if isinstance(names, dict):
        return names.get(cls_id, str(cls_id))
    try:
        return names[cls_id]
    except Exception:
        return str(cls_id)

# =========================
# VİDEO
# =========================
cap = cv2.VideoCapture(VIDEO_IN)
if not cap.isOpened():
    raise RuntimeError(f"Video açılamadı: {VIDEO_IN}")

fps  = cap.get(cv2.CAP_PROP_FPS)
fps  = 30 if (not fps or fps <= 1 or math.isnan(fps)) else fps
w    = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h    = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (w, h))
if not out.isOpened():
    fourcc = cv2.VideoWriter_fourcc(*"XVID")
    VIDEO_OUT = VIDEO_OUT.rsplit(".", 1)[0] + ".avi"
    out = cv2.VideoWriter(VIDEO_OUT, fourcc, fps, (w, h))
    if not out.isOpened():
        raise RuntimeError(f"VideoWriter açılamadı: {VIDEO_OUT}")

print(f"[INFO] Girdi: {VIDEO_IN} | FPS:{fps:.2f} | Boyut:{w}x{h}")
print(f"[INFO] Çıktı: {VIDEO_OUT}")

# =========================
# ÇİZİM
# =========================
def draw_box_with_label(img, x1, y1, x2, y2, label):
    cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
    (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    y_text = max(0, y1 - th - 6)
    cv2.rectangle(img, (x1, y_text), (x1 + tw + 6, y_text + th + 6), (0,255,0), -1)
    cv2.putText(img, label, (x1 + 3, y_text + th),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 2, cv2.LINE_AA)

# =========================
# İŞLE + SAY (TEK GEÇİŞ) Burası önemli 
# =========================
prev_t = time.time()
label_counter = Counter()
frame_idx = 0

while True:
    ok, frame = cap.read()
    if not ok:
        break
    frame_idx += 1

    results = model.predict(
        source=frame,
        imgsz=IMG_SIZE,
        conf=CONF_THR,
        iou=IOU_THR,
        device=DEVICE,
        verbose=False
    )
    r = results[0]

    if r.boxes is not None and len(r.boxes) > 0:
        boxes = r.boxes
        # 1) ÇİZ: tüm kutuları çizelim
        for i in range(len(boxes)):
            x1, y1, x2, y2 = boxes.xyxy[i].int().tolist()
            conf = float(boxes.conf[i])
            cls_id = int(boxes.cls[i])
            label = f"{id2name(cls_id)} {conf:.2f}"
            draw_box_with_label(frame, x1, y1, x2, y2, label)

        # 2) SAY: bu frame’de EN YÜKSEK güvene 1 oy
        best_i = int(boxes.conf.argmax())
        best_cls = int(boxes.cls[best_i])
        label_counter[id2name(best_cls)] += 1

    # FPS yaz
    now = time.time()
    fps_live = 1.0 / max(1e-6, (now - prev_t))
    prev_t = now
    cv2.putText(frame, f"FPS: {fps_live:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 2, cv2.LINE_AA)

    out.write(frame)

    if SHOW_WIN:
        cv2.imshow("Detections", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

cap.release()
out.release()
if SHOW_WIN:
    cv2.destroyAllWindows()

# =========================
# SONUÇ
# =========================
if not label_counter:
    print("No detections counted; cannot build prompt.")
    most_common_label = None
else:
    most_common_label, count = label_counter.most_common(1)[0]
    print(f"Most frequent aircraft: {most_common_label} (frames: {count})")
        
if most_common_label:
    import google.generativeai as genai

    # Güvenli öneri: anahtarı env var ile ver (örn. setx GOOGLE_API_KEY "xxx")
    # genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
    genai.configure(api_key="AIzaSyC1ZBELHRwArO-sn1UT7X0_H1AuCJ5P8H4")  # şu anki kullanımın gibi

    gmodel = genai.GenerativeModel("gemini-1.5-flash")
    prompt = (
        f"Give me the maximum speed, internal fuel (or oil if only that is public), "
        f"and service ceiling for the aircraft {most_common_label}. If exact data is "
        f"classified or varies by variant, give a reasonable public range and note that. be more brief think that the pilot going to use this informations dont use asterix "
    )

    response = gmodel.generate_content(prompt)
    answer = response.text
    print(answer)

    from gtts import gTTS
    import playsound
    tts = gTTS(answer)
    tts.save("aircraft_info.mp3")
    playsound.playsound("aircraft_info.mp3")

