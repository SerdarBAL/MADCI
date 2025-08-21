from __future__ import annotations
import os
import math
import time
import tempfile
import shutil
import subprocess
from pathlib import Path
from collections import Counter
from typing import Tuple, Optional

import cv2
import gradio as gr

# (OPSİYONEL) FFmpeg yolu — senin kurulumun:
os.environ["FFMPEG_BIN"] = r"C:\Users\visea\Desktop\ffmpeg.exe"

# ==============================
# Dil haritası (Gemini cevabı + TTS)
# ==============================
LANG_CHOICES = [
    ("English", "en"), ("Turkish", "tr"), ("German", "de"), ("French", "fr"), ("Spanish", "es"),
    ("Italian", "it"), ("Portuguese", "pt"), ("Polish", "pl"), ("Russian", "ru"), ("Arabic", "ar"),
]
LANG_NAME_BY_CODE = {code: name for name, code in LANG_CHOICES}

# ==============================
# FFmpeg yardımcıları
# ==============================
def _resolve_ffmpeg() -> Optional[str]:
    # 0) Env ile verilmiş mi?
    env_path = os.environ.get("FFMPEG_BIN")
    if env_path and Path(env_path).exists():
        return env_path
    # 1) PATH içinde mi?
    which = shutil.which("ffmpeg")
    if which:
        return which
    # 2) Olası yollar (kendine göre ekleyebilirsin)
    candidates = [
        r"C:\Users\visea\Desktop\ffmpeg.exe",
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Users\visea\Downloads\ffmpeg\bin\ffmpeg.exe",
    ]
    for c in candidates:
        if Path(c).exists():
            return c
    return None

def _ffprobe_duration(ffmpeg_bin: str, path: str) -> float:
    """Dosya süresi (saniye)."""
    ffprobe = ffmpeg_bin.replace("ffmpeg", "ffprobe")
    p = subprocess.run(
        [ffprobe, "-v", "error", "-show_entries", "format=duration",
         "-of", "default=nk=1:nw=1", path],
        capture_output=True, text=True
    )
    try:
        return float(p.stdout.strip())
    except Exception:
        return 0.0

def _has_audio(ffmpeg_bin: str, path: str) -> bool:
    """İlk audio stream var mı?"""
    ffprobe = ffmpeg_bin.replace("ffmpeg", "ffprobe")
    p = subprocess.run(
        [ffprobe, "-v", "error", "-select_streams", "a:0",
         "-show_entries", "stream=index", "-of", "csv=p=0", path],
        capture_output=True, text=True
    )
    return p.returncode == 0 and p.stdout.strip() != ""

# ==============================
# Ana işlem fonksiyonu
# ==============================
def process_video(
    video_file: str | Path,              # Girdi video yolu
    weights_file: str | Path,            # YOLO .pt
    img_size: int = 640,
    conf_thr: float = 0.5,
    iou_thr: float = 0.45,
    device_sel: str = "auto",
    use_gemini: bool = True,
    gemini_api_key: str = "",
    tts_lang: str = "en",
    embed_tts: bool = True,
    mix_with_original: bool = False,
    tts_fit_mode: str = "trim",          # <<< YENİ: "trim" (kırp+fade) veya "extend" (videoyu uzat)
    progress: gr.Progress | None = None,
) -> Tuple[str, str, Optional[str]]:
    """
    Dönüş: (bilgi_metni, çıktı_video_path, tts_mp3_path_veya_None)
    """
    # Girdiler
    video_path = Path(str(video_file))
    if not video_path.exists():
        raise gr.Error(f"Input video not found: {video_path}")

    weights_path = Path(str(weights_file))
    if not weights_path.exists():
        raise gr.Error(f"YOLO weights (.pt) not found: {weights_path}")

    # Cihaz seçimi
    if device_sel == "auto":
        try:
            import torch
            device = 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
    elif device_sel == "cpu":
        device = "cpu"
    else:
        try:
            device = int(device_sel.split(":")[1])
        except Exception:
            device = 0

    # Çalışma klasörü
    workdir = Path(tempfile.mkdtemp(prefix="yolo_ui_"))
    output_video = workdir / (video_path.stem + "_yolo.mp4")
    tts_path = workdir / "aircraft_info.mp3"

    # YOLO yükle
    if progress: progress(0.02, desc="Loading YOLO model…")
    from ultralytics import YOLO
    model = YOLO(str(weights_path))

    # Sınıf isimleri
    names = getattr(model.model, "names", None) or getattr(model, "names", {})
    def id2name(cls_id: int) -> str:
        if isinstance(names, dict):
            return names.get(int(cls_id), str(int(cls_id)))
        try:
            return names[int(cls_id)]
        except Exception:
            return str(int(cls_id))

    # Video aç/yaz
    if progress: progress(0.04, desc="Opening video…")
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise gr.Error(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = 30 if (not fps or fps <= 1 or math.isnan(fps)) else fps
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Not: OpenCV mp4v yazar → sonra FFmpeg ile H.264'e çeviriyoruz (tarayıcı uyumu için)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(output_video), fourcc, fps, (w, h))
    if not out.isOpened():
        cap.release()
        raise gr.Error("Failed to open VideoWriter for output.")

    # Döngü
    label_counter = Counter()
    prev_t = time.time()
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_idx = 0

    if progress: progress(0.06, desc="Processing frames…")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_idx += 1

        results = model.predict(
            source=frame, imgsz=img_size, conf=conf_thr, iou=iou_thr,
            device=device, verbose=False
        )
        r = results[0]

        if r.boxes is not None and len(r.boxes) > 0:
            boxes = r.boxes
            for i in range(len(boxes)):
                x1, y1, x2, y2 = boxes.xyxy[i].int().tolist()
                conf = float(boxes.conf[i])
                cls_id = int(boxes.cls[i])
                label = f"{id2name(cls_id)} {conf:.2f}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                y_text = max(0, y1 - th - 6)
                cv2.rectangle(frame, (x1, y_text), (x1 + tw + 6, y_text + th + 6), (0, 255, 0), -1)
                cv2.putText(frame, label, (x1 + 3, y_text + th),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)

            best_i = int(boxes.conf.argmax())
            best_cls = int(boxes.cls[best_i])
            label_counter[id2name(best_cls)] += 1

        now = time.time()
        fps_live = 1.0 / max(1e-6, (now - prev_t))
        prev_t = now
        cv2.putText(frame, f"FPS: {fps_live:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2, cv2.LINE_AA)

        out.write(frame)

        if progress and total_frames > 0 and frame_idx % 10 == 0:
            progress(0.06 + 0.9 * (frame_idx / total_frames),
                     desc=f"Processing… {frame_idx}/{total_frames}")

    cap.release()
    out.release()

    # En sık sınıf
    if not label_counter:
        info_text = "No detections counted; cannot build prompt."
        most_label = None
    else:
        most_label, count = label_counter.most_common(1)[0]
        info_text = f"Most frequent class: {most_label} (frames: {count})\n"

    # Gemini + TTS
    tts_file_to_return: Optional[str] = None
    if use_gemini and most_label:
        if not gemini_api_key:
            info_text += "\nGemini API key not provided; skipping specs."
        else:
            try:
                if progress: progress(desc="Querying Gemini…")
                import google.generativeai as genai
                genai.configure(api_key=gemini_api_key)
                gmodel = genai.GenerativeModel("gemini-1.5-flash")
                resp_lang_name = LANG_NAME_BY_CODE.get(tts_lang or "en", "English")
                prompt = (
                    f"Answer strictly in {resp_lang_name}. "
                    f"Give the maximum speed, internal fuel (or oil if only that is public), "
                    f"and service ceiling for the aircraft {most_label}. "
                    f"If exact data is classified or varies by variant, give a reasonable public range and note that. "
                    f"Be brief. The target audience is a pilot. Do not use asterisks."
                )
                response = gmodel.generate_content(prompt)
                answer = (getattr(response, "text", "") or "").strip()
            except Exception as e:
                answer = f"Gemini error: {e}"
            info_text += "\n\n" + answer

            # TTS
            try:
                if progress: progress(desc="Generating TTS…")
                from gtts import gTTS
                tts = gTTS(answer, lang=tts_lang or "en")
                tts.save(str(tts_path))
                tts_file_to_return = str(tts_path)
            except Exception as e:
                info_text += f"\nTTS error: {e}"

    # FFmpeg ile TTS'yi videoya gömme
    ffmpeg_bin = _resolve_ffmpeg()
    if embed_tts and tts_file_to_return and Path(tts_file_to_return).exists():
        if not ffmpeg_bin:
            info_text += "\nFFmpeg not found (add to PATH or set FFMPEG_BIN). Skipping embedding."
        else:
            try:
                if progress: progress(desc="Embedding audio…")

                merged_path = output_video.with_name(output_video.stem + "_with_audio.mp4")
                dur_v = _ffprobe_duration(ffmpeg_bin, str(output_video))
                dur_t = _ffprobe_duration(ffmpeg_bin, str(tts_file_to_return))
                has_orig_audio = _has_audio(ffmpeg_bin, str(video_path))

                # H.264 + AAC çıkış (tarayıcı dostu)
                if tts_fit_mode == "extend" and dur_t > dur_v:
                    # Videoyu TTS kadar uzat (son kareyi dondur)
                    extra = max(dur_t - dur_v, 0.0)
                    if mix_with_original and has_orig_audio:
                        # orijinal sesi de pad'leyip TTS ile karıştır
                        fc = (
                            f"[0:v]tpad=stop_mode=clone:stop_duration={extra:.3f}[vpad];"
                            f"[1:a]apad=pad_dur={extra:.3f}[a1];"
                            f"[2:a]anull[a2];"
                            f"[a1][a2]amix=inputs=2:duration=longest:weights=0.3|1.0[aout]"
                        )
                        cmd = [
                            ffmpeg_bin, "-y",
                            "-i", str(output_video),        # 0: işlenmiş video (sessiz)
                            "-i", str(video_path),          # 1: orijinal video (vars. ses)
                            "-i", str(tts_file_to_return),  # 2: tts
                            "-filter_complex", fc,
                            "-map", "[vpad]", "-map", "[aout]",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "192k",
                            "-movflags", "+faststart",
                            str(merged_path)
                        ]
                    else:
                        # Sadece TTS; videoyu uzat, TTS’yi aynen koy
                        fc = f"[0:v]tpad=stop_mode=clone:stop_duration={extra:.3f}[vpad]"
                        cmd = [
                            ffmpeg_bin, "-y",
                            "-i", str(output_video),        # 0
                            "-i", str(tts_file_to_return),  # 1
                            "-filter_complex", fc,
                            "-map", "[vpad]", "-map", "1:a:0",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "192k",
                            "-movflags", "+faststart",
                            str(merged_path)
                        ]
                else:
                    # TTS’yi videonun süresine kırp + yumuşak fade-out
                    fade_start = max(dur_v - 1.0, 0.0)
                    if mix_with_original and has_orig_audio:
                        fc = (
                            f"[1:a]atrim=0:{dur_v:.3f},afade=t=out:st={fade_start:.3f}:d=1[a1];"
                            f"[0:a]atrim=0:{dur_v:.3f}[a0];"
                            f"[a0][a1]amix=inputs=2:duration=first:weights=0.3|1.0[aout]"
                        )
                        cmd = [
                            ffmpeg_bin, "-y",
                            "-i", str(video_path),          # 0: orijinal (sesi alacağız)
                            "-i", str(tts_file_to_return),  # 1: tts
                            "-i", str(output_video),        # 2: video (ses yok)
                            "-filter_complex", fc,
                            "-map", "2:v:0", "-map", "[aout]",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "192k",
                            "-movflags", "+faststart",
                            str(merged_path)
                        ]
                    else:
                        fc = f"[1:a]atrim=0:{dur_v:.3f},afade=t=out:st={fade_start:.3f}:d=1[a1]"
                        cmd = [
                            ffmpeg_bin, "-y",
                            "-i", str(output_video),        # 0: video
                            "-i", str(tts_file_to_return),  # 1: tts
                            "-filter_complex", fc,
                            "-map", "0:v:0", "-map", "[a1]",
                            "-c:v", "libx264", "-pix_fmt", "yuv420p",
                            "-c:a", "aac", "-b:a", "192k",
                            "-movflags", "+faststart",
                            str(merged_path)
                        ]

                # print("FFmpeg:", " ".join(cmd))
                subprocess.run(cmd, check=True)
                output_video = merged_path
                tts_file_to_return = None  # Artık ses videoda

            except Exception as e:
                info_text += f"\nAudio embedding error: {e}"

    return info_text, str(output_video), tts_file_to_return

# ==============================
# Gradio UI
# ==============================
def run_ui():
    with gr.Blocks(fill_height=True, theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 🛩️ YOLO Video Processor\nUpload, detect, and get brief specs (Gemini + TTS).")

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
            tts_lang = gr.Dropdown(choices=[c[1] for c in LANG_CHOICES], value="en",
                                   label="Language (answer + TTS)")

        with gr.Row():
            gemini_api_key = gr.Textbox(type="password", label="Gemini API Key (not stored)")
            embed_tts = gr.Checkbox(value=True, label="Embed TTS into output video")
            mix_with_original = gr.Checkbox(value=False, label="Mix original audio (30%) with TTS")
            tts_fit_mode = gr.Dropdown(choices=["trim", "extend"], value="trim",
                                       label="If TTS is longer than video")

        run_btn = gr.Button("Run", variant="primary")

        info = gr.Textbox(label="Info / Specs", lines=8)
        out_video = gr.Video(label="Processed Video", format="mp4", autoplay=True)
        out_audio = gr.Audio(label="TTS Audio (if not embedded)", type="filepath")

        # progress nesnesi gradio tarafından en sona enjekte edilir; parametreleri tek tek alalım:
        def _wrap(
            video, weights,
            img_size, conf_thr, iou_thr, device_sel,
            use_gemini, gemini_api_key, tts_lang,
            embed_tts, mix_with_original, tts_fit_mode,
            progress=gr.Progress()
        ):
            if video is None:
                raise gr.Error("Please upload an input video.")
            if weights is None:
                raise gr.Error("Please provide YOLO weights (.pt).")

            # Gradio bazen dict döndürür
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

            return process_video(
                video_path, weights_path,
                img_size, conf_thr, iou_thr, device_sel,
                use_gemini, gemini_api_key, tts_lang,
                embed_tts, mix_with_original, tts_fit_mode,
                progress=progress
            )

        run_btn.click(
            _wrap,
            inputs=[video_in, weights_in, img_size, conf_thr, iou_thr, device_sel,
                    use_gemini, gemini_api_key, tts_lang, embed_tts, mix_with_original, tts_fit_mode],
            outputs=[info, out_video, out_audio],
        )

        gr.Markdown(
            "**Notes**\n"
            "- API key is used only for this run; it is not stored.\n"
            "- Output video is H.264/AAC (`yuv420p`) with `+faststart`, so it plays inline in the browser.\n"
            "- If TTS is longer than the video, choose *trim* (default) or *extend*.\n"
            "- For very long videos, lower `Image Size` to speed up inference."
        )
    return demo

# ==============================
# Main
# ==============================
if __name__ == "__main__":
    app = run_ui()
    app.launch()
