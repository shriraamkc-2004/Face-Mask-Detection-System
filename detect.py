"""
detect.py - MaskGuard Face Mask Detector v2.0
Real-time webcam detection with modern HUD overlay.

Author : You
Model  : MobileNetV2  (mask / no-mask)
Engine : OpenCV DNN   (ResNet-10 SSD face detector)
"""
import os, time, urllib.request, pathlib, math
from datetime import datetime

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from tensorflow.keras.models import load_model

# ╔═══════════════════════════════════════════════╗
# ║  SETTINGS — change these to fit your setup    ║
# ╚═══════════════════════════════════════════════╝
CAMERA_INDEX   = 0          # Camera device index (run test_camera.py to find yours)
CONFIDENCE_MIN = 0.5        # Minimum face-detection confidence (0.0 – 1.0)
IMG_SIZE       = 224        # Input resolution for the classifier
RESOLUTION     = (960, 720) # Webcam capture resolution (width, height)

MODEL_PATH  = "mask_detector.keras"
FACE_PROTO  = "face_detector/deploy.prototxt"
FACE_MODEL  = "face_detector/res10_300x300_ssd_iter_140000.caffemodel"

# ── MaskGuard UI Colour Palette ───────────────────────────────
BG_DARK       = (18, 18, 24)
BG_PANEL      = (28, 28, 40)
ACCENT_CYAN   = (220, 200, 40)
ACCENT_GREEN  = (80, 220, 120)
ACCENT_RED    = (70, 70, 255)
ACCENT_BLUE   = (220, 160, 50)
TEXT_WHITE     = (240, 240, 245)
TEXT_DIM       = (140, 140, 160)
BORDER_COLOR   = (60, 60, 80)

# ── Detection Label Map ───────────────────────────────────────
LABEL_MAP = {
    0: ("Mask On",  ACCENT_GREEN),   # index 0 = with_mask
    1: ("No Mask",  ACCENT_RED),     # index 1 = without_mask
}


# ═══════════════════════════════════════════════════════════════
#   FACE DETECTOR DOWNLOADER
# ═══════════════════════════════════════════════════════════════
def download_face_detector():
    """Auto-download OpenCV DNN face detector weights if missing."""
    pathlib.Path("face_detector").mkdir(exist_ok=True)
    files = {
        FACE_PROTO: "https://raw.githubusercontent.com/opencv/opencv/master/samples/dnn/face_detector/deploy.prototxt",
        FACE_MODEL: "https://github.com/opencv/opencv_3rdparty/raw/dnn_samples_face_detector_20170830/res10_300x300_ssd_iter_140000.caffemodel",
    }
    for path, url in files.items():
        if not os.path.exists(path):
            urllib.request.urlretrieve(url, path)


# ═══════════════════════════════════════════════════════════════
#   CAMERA HELPER
# ═══════════════════════════════════════════════════════════════
def open_camera(index):
    """Open webcam with MSMF backend, fall back to default, warm up."""
    cap = cv2.VideoCapture(index, cv2.CAP_MSMF)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        return None
    time.sleep(1.5)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  RESOLUTION[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, RESOLUTION[1])
    for _ in range(15):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            return cap
        time.sleep(0.1)
    cap.release()
    return None


# ═══════════════════════════════════════════════════════════════
#   MASKGUARD UI  —  DRAWING PRIMITIVES
# ═══════════════════════════════════════════════════════════════
def overlay_panel(img, x1, y1, x2, y2, alpha=0.75):
    """Draw a semi-transparent dark panel with a subtle border."""
    overlay = img.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), BG_PANEL, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    cv2.rectangle(img, (x1, y1), (x2, y2), BORDER_COLOR, 1)


def draw_corner_box(img, x1, y1, x2, y2, color, t=2, length=22):
    """Draw modern corner-accent bounding box with a soft glow."""
    corners = [
        ((x1, y1), (x1 + length, y1), (x1, y1 + length)),
        ((x2, y1), (x2 - length, y1), (x2, y1 + length)),
        ((x1, y2), (x1 + length, y2), (x1, y2 - length)),
        ((x2, y2), (x2 - length, y2), (x2, y2 - length)),
    ]
    for corner, h_end, v_end in corners:
        cv2.line(img, corner, h_end, color, t)
        cv2.line(img, corner, v_end, color, t)
    # subtle inner glow
    glow = img.copy()
    cv2.rectangle(glow, (x1 + 1, y1 + 1), (x2 - 1, y2 - 1), color, 1)
    cv2.addWeighted(glow, 0.3, img, 0.7, 0, img)


def draw_confidence_bar(img, x, y, w, conf, color):
    """Thin horizontal progress bar showing prediction confidence."""
    bar_h = 4
    bar_y = y + 6
    cv2.rectangle(img, (x, bar_y), (x + w, bar_y + bar_h), (50, 50, 60), -1)
    fill_w = int(w * conf / 100)
    if fill_w > 0:
        cv2.rectangle(img, (x, bar_y), (x + fill_w, bar_y + bar_h), color, -1)


def draw_label_tag(img, text, conf_text, x, y, color):
    """Coloured tag with label, confidence %, and a confidence bar."""
    font = cv2.FONT_HERSHEY_DUPLEX
    full = f" {text}  {conf_text} "
    (tw, th), _ = cv2.getTextSize(full, font, 0.52, 1)
    pad_x, pad_y = 10, 8
    tag_x1 = x
    tag_y2 = y - 4                # 4px gap above bounding box
    tag_y1 = tag_y2 - th - pad_y * 2
    tag_x2 = x + tw + pad_x * 2

    # Clamp within frame bounds
    h, w = img.shape[:2]
    if tag_y1 < 0:
        tag_y1 = 0
        tag_y2 = th + pad_y * 2
    if tag_x2 > w:
        tag_x2 = w - 1
        tag_x1 = tag_x2 - tw - pad_x * 2

    overlay = img.copy()
    cv2.rectangle(overlay, (tag_x1, tag_y1), (tag_x2, tag_y2), color, -1)
    cv2.addWeighted(overlay, 0.85, img, 0.15, 0, img)

    cv2.putText(img, full, (tag_x1 + pad_x, tag_y2 - pad_y), font, 0.52, (255, 255, 255), 1)
    draw_confidence_bar(img, tag_x1, tag_y2, tag_x2 - tag_x1, float(conf_text.replace('%', '')), color)


def draw_fps_ring(img, cx, cy, fps, radius=24):
    """Circular FPS gauge — green/yellow/red based on performance."""
    overlay = img.copy()
    cv2.circle(overlay, (cx, cy), radius + 6, BG_PANEL, -1)
    cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)
    cv2.circle(img, (cx, cy), radius + 6, BORDER_COLOR, 1)

    max_fps = 30.0
    ratio = min(fps / max_fps, 1.0)
    arc_color = ACCENT_GREEN if ratio > 0.6 else (ACCENT_CYAN if ratio > 0.3 else ACCENT_RED)

    angle = int(360 * ratio)
    if angle > 0:
        cv2.ellipse(img, (cx, cy), (radius, radius), 0, -90, -90 + angle, arc_color, 3)

    cv2.circle(img, (cx, cy), radius - 4, BG_DARK, -1)

    font = cv2.FONT_HERSHEY_DUPLEX
    fps_text = f"{fps:.0f}"
    (tw, th), _ = cv2.getTextSize(fps_text, font, 0.5, 1)
    cv2.putText(img, fps_text, (cx - tw // 2, cy + th // 2), font, 0.5, TEXT_WHITE, 1)
    (tw2, _), _ = cv2.getTextSize("FPS", font, 0.28, 1)
    cv2.putText(img, "FPS", (cx - tw2 // 2, cy + th // 2 + 14), font, 0.28, TEXT_DIM, 1)


def draw_status_dot(img, x, y, active, label):
    """Small circle indicator with a text label."""
    color = ACCENT_GREEN if active else ACCENT_RED
    cv2.circle(img, (x, y), 5, color, -1)
    cv2.circle(img, (x, y), 7, color, 1)
    font = cv2.FONT_HERSHEY_DUPLEX
    cv2.putText(img, label, (x + 14, y + 4), font, 0.38, TEXT_DIM, 1)


# ═══════════════════════════════════════════════════════════════
#   HUD  —  HEADS-UP DISPLAY OVERLAY
# ═══════════════════════════════════════════════════════════════
def draw_hud(frame, faces, masks, fps, elapsed):
    """Render the full HUD: stats panel, FPS ring, status bar, timer."""
    h, w = frame.shape[:2]
    font = cv2.FONT_HERSHEY_DUPLEX

    # ── Left stats panel ──
    panel_w, panel_h = 290, 190
    px, py = 16, 16
    overlay_panel(frame, px, py, px + panel_w, py + panel_h, alpha=0.8)

    # Title row (two-line layout to avoid overlap)
    cv2.putText(frame, "MASKGUARD", (px + 14, py + 28), font, 0.6, ACCENT_CYAN, 2)
    cv2.putText(frame, "Face Mask Detector", (px + 14, py + 46), font, 0.34, TEXT_DIM, 1)
    cv2.line(frame, (px + 14, py + 55), (px + panel_w - 14, py + 55), BORDER_COLOR, 1)

    # FPS ring (top-right of panel, clear of text)
    draw_fps_ring(frame, px + panel_w - 40, py + 90, fps)

    # Stat rows (spread out to prevent overlap)
    no_mask = faces - masks
    y_off = py + 68

    cv2.putText(frame, "Faces",  (px + 20,  y_off),      font, 0.32, TEXT_DIM, 1)
    cv2.putText(frame, f"{faces}", (px + 20,  y_off + 22), font, 0.6, TEXT_WHITE, 1)

    cv2.putText(frame, "Mask On",  (px + 100, y_off),      font, 0.32, TEXT_DIM, 1)
    cv2.putText(frame, f"{masks}", (px + 100, y_off + 22), font, 0.6, ACCENT_GREEN, 1)

    cv2.putText(frame, "No Mask",     (px + 185, y_off),      font, 0.32, TEXT_DIM, 1)
    cv2.putText(frame, f"{no_mask}",  (px + 185, y_off + 22), font, 0.6, ACCENT_RED, 1)

    # Status bar
    y_status = py + panel_h - 28
    cv2.line(frame, (px + 14, y_status - 8), (px + panel_w - 14, y_status - 8), BORDER_COLOR, 1)
    draw_status_dot(frame, px + 20,  y_status + 6, True,      "Camera")
    draw_status_dot(frame, px + 130, y_status + 6, faces > 0, "Detecting")

    # ── Bottom control hint ──
    overlay_panel(frame, px, h - 40, px + 240, h - 10, alpha=0.7)
    cv2.putText(frame, "[Q] Quit    [S] Screenshot", (px + 14, h - 18), font, 0.35, TEXT_DIM, 1)

    # ── Top-right session timer ──
    mins = int(elapsed) // 60
    secs = int(elapsed) % 60
    time_str = f"{mins:02d}:{secs:02d}"
    (tw, _), _ = cv2.getTextSize(time_str, font, 0.38, 1)
    overlay_panel(frame, w - tw - 36, py, w - 16, py + 34, alpha=0.7)
    cv2.putText(frame, time_str, (w - tw - 26, py + 24), font, 0.38, TEXT_DIM, 1)


# ═══════════════════════════════════════════════════════════════
#   STARTUP ANIMATION
# ═══════════════════════════════════════════════════════════════
def show_startup_screen(width=960, height=720):
    """Show a brief animated splash before live detection begins."""
    steps = [
        ("Initializing MaskGuard Engine...",    0.3),
        ("Loading face detection model...", 0.4),
        ("Preparing mask classifier...",    0.3),
    ]
    font = cv2.FONT_HERSHEY_DUPLEX

    for step_idx, (text, delay) in enumerate(steps):
        frame = np.full((height, width, 3), BG_DARK, dtype=np.uint8)

        # Logo
        cv2.putText(frame, "MASKGUARD", (width // 2 - 110, height // 2 - 60), font, 1.4, ACCENT_CYAN, 2)
        cv2.putText(frame, "FACE  MASK  DETECTOR", (width // 2 - 120, height // 2 - 20), font, 0.5, TEXT_DIM, 1)

        # Step text
        cv2.putText(frame, text, (width // 2 - 140, height // 2 + 40), font, 0.42, TEXT_WHITE, 1)

        # Progress bar
        bar_w = 300
        bar_x = width // 2 - bar_w // 2
        bar_y = height // 2 + 70
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + 4), (50, 50, 60), -1)
        fill = int(bar_w * (step_idx + 1) / len(steps))
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + 4), ACCENT_CYAN, -1)

        cv2.imshow("MaskGuard — Face Mask Detector", frame)
        cv2.waitKey(1)
        time.sleep(delay)


# ═══════════════════════════════════════════════════════════════
#   TERMINAL BANNER
# ═══════════════════════════════════════════════════════════════
def print_banner():
    print()
    print("  +--------------------------------------------+")
    print("  |      MASKGUARD  DETECTOR  v2.0             |")
    print("  |  Real-time face mask detection system      |")
    print("  +--------------------------------------------+")
    print()


# ═══════════════════════════════════════════════════════════════
#   MAIN LOOP
# ═══════════════════════════════════════════════════════════════
def main():
    print_banner()

    # ── Check model ──
    if not os.path.exists(MODEL_PATH):
        print(f"  [x]  Model file not found: {MODEL_PATH}")
        print(f"       Run:  python train_model.py\n")
        return

    # ── Face detector ──
    print("  [-]  Downloading face detector assets...")
    download_face_detector()
    print("  [+]  Face detector ready")

    # ── Mask classifier ──
    print("  [-]  Loading mask classifier...")
    model = load_model(MODEL_PATH)
    print(f"  [+]  Model loaded  ->  {model.output_shape}")

    # ── DNN face network ──
    print("  [-]  Loading face detection network...")
    face_net = cv2.dnn.readNet(FACE_PROTO, FACE_MODEL)
    print("  [+]  Face network ready")

    # ── Camera ──
    print(f"  [-]  Opening camera {CAMERA_INDEX}...")
    cap = open_camera(CAMERA_INDEX)
    if cap is None:
        print(f"  [x]  Camera {CAMERA_INDEX} failed! Change CAMERA_INDEX.")
        print(f"       Run:  python test_camera.py\n")
        return
    print("  [+]  Camera ready")

    print()
    print("  ----------------------------------------------")
    print("  |  Running live detection                    |")
    print("  |  [Q] Quit   [S] Screenshot                 |")
    print("  ----------------------------------------------")
    print()

    # ── Splash screen ──
    show_startup_screen(RESOLUTION[0], RESOLUTION[1])

    prev       = time.time()
    start_time = prev
    fails      = 0

    # ── Detection loop ──
    while True:
        ret, frame = cap.read()
        if not ret or frame is None or frame.size == 0:
            fails += 1
            if fails > 30:
                break
            continue
        fails = 0

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]

        # Face detection via DNN
        blob = cv2.dnn.blobFromImage(frame, 1.0, (300, 300), (104.0, 177.0, 123.0))
        face_net.setInput(blob)
        dets = face_net.forward()

        faces, locs = [], []
        for i in range(dets.shape[2]):
            if dets[0, 0, i, 2] < CONFIDENCE_MIN:
                continue
            x1 = max(0, int(dets[0, 0, i, 3] * w))
            y1 = max(0, int(dets[0, 0, i, 4] * h))
            x2 = min(w - 1, int(dets[0, 0, i, 5] * w))
            y2 = min(h - 1, int(dets[0, 0, i, 6] * h))
            face = frame[y1:y2, x1:x2]
            if face.size == 0:
                continue
            face_rgb = cv2.cvtColor(face, cv2.COLOR_BGR2RGB)
            face_rgb = cv2.resize(face_rgb, (IMG_SIZE, IMG_SIZE))
            faces.append(preprocess_input(img_to_array(face_rgb)))
            locs.append((x1, y1, x2, y2))

        # Mask classification
        preds = []
        if faces:
            preds = model.predict(np.array(faces, dtype="float32"), verbose=0)

        # Draw results
        mask_count = 0
        for (x1, y1, x2, y2), pred in zip(locs, preds):
            idx = int(np.argmax(pred))
            conf = pred[idx] * 100
            label_text, color = LABEL_MAP[idx]
            conf_text = f"{conf:.0f}%"

            if idx == 0:
                mask_count += 1

            draw_corner_box(frame, x1, y1, x2, y2, color, t=2, length=20)
            draw_label_tag(frame, label_text, conf_text, x1, y1, color)

        # HUD overlay
        now     = time.time()
        fps     = 1.0 / (now - prev + 1e-6)
        elapsed = now - start_time
        prev    = now

        draw_hud(frame, len(locs), mask_count, fps, elapsed)

        # Display & handle keys
        cv2.imshow("MaskGuard — Face Mask Detector", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            print("  Session ended.\n")
            break
        elif key == ord("s"):
            fn = f"screenshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
            cv2.imwrite(fn, frame)
            print(f"  Screenshot saved: {fn}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
