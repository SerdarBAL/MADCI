from __future__ import annotations
import os
import math
import time
import tempfile
from pathlib import Path
from collections import Counter
from typing import Tuple, Optional

import cv2
import gradio as gr

# ------------------------------
# Bu fonksiyonla videoyu işliyorum:
# - YOLO modelimi yüklüyorum
# - Kare kare tahmin alıyorum
# - Kutuları çiziyorum (etiketleri gösteriyorum)
# - En sık görülen sınıfı sayıyorum
# - İstersem Gemini + TTS ile kısa teknik bilgi üretip videoya gömüyorum
# ------------------------------
def process_video(
    video_file: str | Path,              # İşleyeceğim video dosyasının yolu
    weights_file: str | Path,            # Kendi YOLO .pt ağırlığım
    img_size: int = 640,                 # Giriş boyutunu burada ayarlıyorum
    conf_thr: float = 0.5,               # Model ne kadar emin olmalı (confidence)
    iou_thr: float = 0.45,               # Kutu çakışmalarını budamak için IoU eşiğim
    device_sel: str = "auto",            # "auto" (varsa GPU), "cpu" ya da "cuda:0"
    use_gemini: bool = True,             # Gemini’den kısa teknik özet almak istiyor muyum?
    gemini_api_key: str = "",            # Gemini anahtarımı buradan veriyorum (boşsa atlıyorum)
    tts_lang: str = "en",                # TTS dilini seçiyorum
    embed_tts: bool = True,              # Üretilen sesi videoya gömeyim mi?
    mix_with_original: bool = False,     # Orijinal ses varsa %30 karıştırayım mı?
    progress: gr.Progress | None = None, # Gradio progress bar (varsa güncelliyorum)
) -> Tuple[str, str, Optional[str]]:
    """Döndürdüğüm değerler: (bilgi_metni, çıktı_video_path, tts_mp3_path_veya_None)."""

    # Girdi yollarını kontrol ediyorum
    video_path = Path(str(video_file))
    if not video_path.exists():
        raise gr.Error(f"Input video not found: {video_path}")

    weights_path = Path(str(weights_file))
    if not weights_path.exists():
        raise gr.Error(f"YOLO weights (.pt) not found: {weights_path}")

    # Cihaz seçimimi yapıyorum (CUDA varsa 0. GPU, yoksa CPU)
    if device_sel == "auto":
        try:
            import torch
            device = 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    elif device_sel == "cpu":
        device = "cpu"
    else:  # "cuda:0" vb.
        try:
            device = int(device_sel.split(":")[1])
        except Exception:
            device = 0

    # Çıkışları geçici bir klasöre yazıyorum (temiz kalması için)
    workdir = Path(tempfile.mkdtemp(prefix="yolo_ui_"))
    output_video = workdir / (video_path.stem + "_yolo.mp4")
    tts_path = workdir / "aircraft_info.mp3"

    # Modelimi yüklüyorum
    if progress: progress(0.02, desc="Loading YOLO model…")
    from ultralytics import YOLO
    model = YOLO(str(weights_path))

    # Sınıf isimlerine ihtiyaç duyuyorum (sayım için)
    names = getattr(model.model, "names", None) or getattr(model, "names", {})
    def id2name(cls_id: int) -> str:
        if isinstance(names, dict):
            return names.get(int(cls_id), str(int(cls_id)))
        try:
            return names[int(cls_id)]
        except Exception:
            return str(int(cls_id))

    # Videoyu açıp çıktı writer’ını hazırlıyorum
    if progress: progress(0.04, desc="Opening video…")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise gr.Error(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = 30 if (not fps or fps <= 1 or math.isnan(fps)) else fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_video), fourcc, fps, (w, h))
    if not out.isOpened():
        raise gr.Error("Failed to open VideoWriter for output.")

    # Sayaçlarımı ve zamanlamayı hazırlıyorum
    label_counter = Counter()
    prev_t = time.time()
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_idx = 0

    if progress: progress(0.06, desc="Processing frames…")

    # Kare kare ilerleyip tahmin alıyorum
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        results = model.predict(
            source=frame,
            imgsz=img_size,
            conf=conf_thr,
            iou=iou_thr,
            device=device,
            verbose=False,
        )
        r = results[0]

        # Eğer bu karede kutular varsa çiziyorum ve sayıyorum
        if r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes

            # Tüm kutuları çiziyorum ve etiketi yazıyorum (sahne üzerinde görmek için)
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].int().tolist()
                conf = float(boxes.conf[i])
                cls_id = int(boxes.cls[i])
                label = f"{id2name(cls_id)} {conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                y_text = max(0, y1 - th - 6)
                cv2.rectangle(frame, (x1, y_text), (x1 + tw + 6, y_text + th + 6), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1 + 3, y_text + th),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

            # Bu karede en yüksek güvene sahip sınıfa 1 oy veriyorum
            best_i = int(boxes.conf.argmax())
            best_cls = int(boxes.cls[best_i])
            label_counter[id2name(best_cls)] += 1

        # Ekrana canlı FPS bilgisini yazıyorum (takip için)
        now = time.time()
        fps_live = 1.0 / max(1e-6, (now - prev_t))
        prev_t = now
        cv2.putText(frame, f"FPS: {fps_live:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        # Bu kareyi çıktı videoya yazıyorum
        out.write(frame)

        # Uzun videolarda ilerleme çubuğunu güncelliyorum
        if progress and total_frames > 0 and frame_idx % 10 == 0:
            progress(0.06 + 0.9 * (frame_idx / total_frames), desc=f"Processing… {frame_idx}/{total_frames}")

    # Kaynakları kapatıyorum
    cap.release()
    out.release()

    # En sık görülen sınıfı raporluyorum
    if not label_counter:
        info_text = "No detections counted; cannot build prompt."
        most_label = None
    else:
        most_label, count = label_counter.most_common(1)[0]
        info_text = f"Most frequent class: {most_label} (frames: {count})\n"

    # İstersem Gemini’den kısa teknik bilgi çekip TTS üretiyorum ve videoya gömüyorum
    tts_file_to_return: Optional[str] = None
    if use_gemini and most_label:
        if not gemini_api_key:
            info_text += "\nGemini API key not provided; skipping specs."
        else:
            if progress: progress(desc="Querying Gemini…")
            import google.generativeai as genai
            genai.configure(api_key=gemini_api_key)
            gmodel = genai.GenerativeModel("gemini-1.5-flash")
            prompt = (
                f"Give me the maximum speed, internal fuel (or oil if only that is public), "
                f"and service ceiling for the aircraft {most_label}. If exact data is "
                f"classified or varies by variant, give a reasonable public range and note that. "
                f"Be brief. The target audience is a pilot. Do not use asterisks."
            )
            try:
                response = gmodel.generate_content(prompt)
                answer = (response.text or "").strip()
            except Exception as e:
                answer = f"Gemini error: {e}"
            info_text += "\n\n" + answer

            # Bu metni TTS ile mp3’e çeviriyorum
            if progress: progress(desc="Generating TTS…")
            try:
                from gtts import gTTS
                tts = gTTS(answer, lang=tts_lang or "en")
                tts.save(str(tts_path))
                tts_file_to_return = str(tts_path)
            except Exception as e:
                info_text += f"\nTTS error: {e}"

            # İstersem TTS’yi videoya gömüyorum (FFmpeg/MoviePy ile)
            if embed_tts and tts_file_to_return and Path(tts_file_to_return).exists():
                if progress: progress(desc="Embedding audio…")
                try:
                    # MoviePy’nin FFmpeg’i bulmasını kolaylaştırıyorum
                    try:
                        import imageio_ffmpeg
                        os.environ["IMAGEIO_FFMPEG_EXE"] = imageio_ffmpeg.get_ffmpeg_exe()
                    except Exception:
                        pass

                    from moviepy.editor import VideoFileClip, AudioFileClip, CompositeAudioClip
                    clip = VideoFileClip(str(output_video))
                    tts_clip = AudioFileClip(tts_file_to_return)
                    if mix_with_original and clip.audio is not None:
                        final_audio = CompositeAudioClip([clip.audio.volumex(0.3), tts_clip])
                    else:
                        final_audio = tts_clip
                    final_audio = final_audio.set_duration(clip.duration)
                    merged_path = output_video.with_name(output_video.stem + "_with_audio.mp4")
                    clip.set_audio(final_audio).write_videofile(
                        str(merged_path), codec="libx264", audio_codec="aac", fps=int(fps)
                    )
                    output_video = merged_path
                except Exception as e:
                    info_text += f"\nAudio embedding error: {e}"

    return info_text, str(output_video), tts_file_to_return


# ------------------------------
# Burada da Gradio arayüzümü kuruyorum:
# - Videoyu ve ağırlığı yüklüyorum
# - Bazı parametreleri slider/dropdown ile ayarlıyorum
# - “Run” ile process_video’yu çağırıyorum
# ------------------------------
LANG_CHOICES = [
    ("English", "en"), ("Turkish", "tr"), ("German", "de"), ("French", "fr"), ("Spanish", "es"),
    ("Italian", "it"), ("Portuguese", "pt"), ("Polish", "pl"), ("Russian", "ru"), ("Arabic", "ar"),
]

def run_ui():
    with gr.Blocks(fill_height=True, theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🛩️ YOLO Video Processor\nBu arayüzle videomu işleyip sonucu anında görebiliyorum.")

        with gr.Row():
            video_in = gr.Video(label="Input Video", sources=["upload"], interactive=True)
            weights_in = gr.File(label="YOLO Weights (.pt)")

        with gr.Row():
            img_size = gr.Slider(320, 1280, value=640, step=32, label="Image Size")
            conf_thr = gr.Slider(0.0, 1.0, value=0.5, step=0.01, label="Confidence Threshold")
            iou_thr  = gr.Slider(0.0, 1.0, value=0.45, step=0.01, label="IoU Threshold")

        with gr.Row():
            device_sel = gr.Dropdown(["auto", "cpu", "cuda:0"], value="auto", label="Device")
            use_gemini = gr.Checkbox(value=True, label="Use Gemini for brief specs")
            tts_lang = gr.Dropdown(choices=[c[1] for c in LANG_CHOICES], value="en", label="TTS Language")

        with gr.Row():
            gemini_api_key = gr.Textbox(type="password", label="Gemini API Key (not stored)")
            embed_tts = gr.Checkbox(value=True, label="Embed TTS into output video")
            mix_with_original = gr.Checkbox(value=False, label="Mix original audio (30%) with TTS")

        run_btn = gr.Button("Run", variant="primary")

        info = gr.Textbox(label="Info / Specs", lines=8)
        out_video = gr.Video(label="Processed Video")
        out_audio = gr.Audio(label="TTS Audio", type="filepath")

        # Bu fonksiyonla UI’den gelen dosya yollarını alıp asıl işlem fonksiyonumu çağırıyorum
        def _wrap(video, weights, *args, progress=gr.Progress()):
            if video is None:
                raise gr.Error("Please upload an input video.")
            if weights is None:
                raise gr.Error("Please provide YOLO weights (.pt).")

            # Gradio bazen 'name', bazen 'path' döndürüyor; ikisini de destekliyorum
            if isinstance(video, (str, Path)):
                video_path = str(video)
            else:
                video_path = video.get("name") or video.get("path")

            if isinstance(weights, (str, Path)):
                weights_path = str(weights)
            else:
                weights_path = weights.get("name") or weights.get("path")

            if not video_path:
                raise gr.Error("Invalid video input.")
            if not weights_path:
                raise gr.Error("Invalid weights input.")

            try:
                return process_video(video_path, weights_path, *args, progress=progress)
            except Exception as e:
                # Hata olursa mesajı ekranda göstermeyi tercih ediyorum
                return (f"Error: {e}", "", "")

        # Run butonunu process fonksiyonuma bağlıyorum
        run_btn.click(
            _wrap,
            inputs=[video_in, weights_in, img_size, conf_thr, iou_thr, device_sel,
                    use_gemini, gemini_api_key, tts_lang, embed_tts, mix_with_original],
            outputs=[info, out_video, out_audio]
        )

        gr.Markdown(
            "**Notlar**\n"
            "- API key’i burada sadece bu çalıştırma için kullanıyorum, saklamıyorum.\n"
            "- Ses gömme sorunu yaşarsam `imageio-ffmpeg` veya sistem FFmpeg yolunu kontrol ediyorum.\n"
            "- Uzun videolarda `Image Size`’ı düşürerek hızı artırıyorum."
        )
    return demo


# Uygulamayı başlatıyorum (public link için share=True diyebilirim)
if __name__ == "__main__":
    app = run_ui()
    app.launch()  # app.launch(share=True) ile herkese açık link de alabilirim
