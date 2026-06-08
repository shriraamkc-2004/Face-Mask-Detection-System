"""
test_camera.py - MaskGuard Face Mask Detector
Scan available camera indices and report which one works.
Run this if detect.py fails to open your webcam.
"""
import cv2
import time

# ── Banner ────────────────────────────────────────────────────
print()
print("  +--------------------------------------------+")
print("  |   MASKGUARD  CAMERA  SCANNER  v2.0         |")
print("  |  Find the working webcam index             |")
print("  +--------------------------------------------+")
print()

MAX_INDEX   = 5   # scan indices 0 to 4
FRAME_TESTS = 10  # frames to attempt per camera

print(f"  Scanning camera indices 0 to {MAX_INDEX - 1}...")
print(f"  Testing {FRAME_TESTS} frames per device")
print()

found_index = None

for i in range(MAX_INDEX):
    print(f"  [{i}]  Testing...", end="  ")

    cap = cv2.VideoCapture(i, cv2.CAP_MSMF)
    if not cap.isOpened():
        print("[x]  Cannot open")
        continue

    time.sleep(1)   # warm-up

    success = 0
    for _ in range(FRAME_TESTS):
        ret, frame = cap.read()
        if ret and frame is not None and frame.size > 0:
            success += 1

    cap.release()

    if success > 0:
        print(f"[+]  Works!  ({success}/{FRAME_TESTS} frames OK)")
        if found_index is None:
            found_index = i
    else:
        print("[x]  Opens but no frames received")

# ── Result ────────────────────────────────────────────────────
print()
print("  ----------------------------------------------")
if found_index is not None:
    print(f"  |  Use this index in detect.py:              |")
    print(f"  |    CAMERA_INDEX = {found_index}                     |")
else:
    print("  |  No working camera found!                  |")
    print("  |  Check webcam permissions / connections.   |")
print("  ----------------------------------------------")
print()
