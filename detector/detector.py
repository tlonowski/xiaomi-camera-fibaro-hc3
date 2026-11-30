#!/usr/bin/env python3
"""
Local YOLOv8n (ONNX) person & dog detector reading an RTSP stream from go2rtc
and triggering Fibaro HC3 virtual motion sensors via REST API (with NMS person counting).
"""
import base64
import json
import os
import select
import ssl
import subprocess
import sys
import time
import urllib.request

import imageio_ffmpeg
import numpy as np
import onnxruntime as ort


def load_dotenv(path: str = ".env") -> None:
    if not os.path.isfile(path):
        return
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip())


load_dotenv()

RTSP_URL = os.environ.get("RTSP_URL", "rtsp://127.0.0.1:8554/corridor")
MODEL_PATH = os.environ.get("MODEL_PATH", "./yolov8n.onnx")

HC3_BASE_URL = os.environ.get("HC3_BASE_URL", "https://192.168.1.10").rstrip("/")
HC3_PERSON_ID = os.environ.get("HC3_PERSON_DEVICE_ID", "1412")
HC3_DOG_ID = os.environ.get("HC3_DOG_DEVICE_ID", "1413")
HC3_USER = os.environ.get("HC3_USER", "admin")
HC3_PASS = os.environ.get("HC3_PASS", "CHANGE_ME")

HC3_PERSON_TRIGGER = f"{HC3_BASE_URL}/api/devices/{HC3_PERSON_ID}/action/triggerMotion"
HC3_PERSON_CLEAR = f"{HC3_BASE_URL}/api/devices/{HC3_PERSON_ID}/action/clearMotion"
HC3_DOG_TRIGGER = f"{HC3_BASE_URL}/api/devices/{HC3_DOG_ID}/action/triggerMotion"

FPS = int(os.environ.get("FPS", "3"))
PERSON_CONF = float(os.environ.get("PERSON_CONF", "0.45"))
DOG_CONF = float(os.environ.get("DOG_CONF", "0.40"))
NMS_IOU_THRESH = float(os.environ.get("NMS_IOU_THRESH", "0.45"))
MOTION_DIFF_THRESH = float(os.environ.get("MOTION_DIFF_THRESH", "3.5"))
DEBOUNCE_SEC = float(os.environ.get("DEBOUNCE_SEC", "3.0"))
EXIT_ABSENCE_SEC = float(os.environ.get("EXIT_ABSENCE_SEC", "2.5"))
FRAME_TIMEOUT_SEC = float(os.environ.get("FRAME_TIMEOUT_SEC", "12.0"))
FRAME_BYTES = 640 * 640 * 3

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE
auth = base64.b64encode(f"{HC3_USER}:{HC3_PASS}".encode()).decode()

opts = ort.SessionOptions()
opts.intra_op_num_threads = 2
opts.inter_op_num_threads = 1
sess = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
out_name = sess.get_outputs()[0].name

ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
last_person_trigger = 0.0
last_sent_count = 0
last_dog_trigger = 0.0
last_skip_log = 0.0

person_present = False
last_person_seen = 0.0
last_person_cx = 320.0
last_person_y2 = 500.0


def call_hc3(url: str, label: str, args=None) -> None:
    payload = json.dumps({"args": args or []}).encode()
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Authorization": f"Basic {auth}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=4, context=ctx) as resp:
            print(f"[{time.strftime('%H:%M:%S')}] {label} -> HC3 {resp.status}", flush=True)
    except Exception as e:
        print(f"[{time.strftime('%H:%M:%S')}] HC3 ERR ({label}): {e}", file=sys.stderr, flush=True)


def log_skip(msg: str) -> None:
    global last_skip_log
    now = time.time()
    if now - last_skip_log >= 2.0:
        last_skip_log = now
        print(f"[{time.strftime('%H:%M:%S')}] SKIP {msg}", flush=True)


def read_exact_timeout(stream, n: int, timeout_sec: float):
    fd = stream.fileno()
    buf = bytearray()
    deadline = time.time() + timeout_sec
    while len(buf) < n:
        rem = deadline - time.time()
        if rem <= 0:
            return "TIMEOUT"
        r, _, _ = select.select([fd], [], [], rem)
        if not r:
            return "TIMEOUT"
        chunk = os.read(fd, n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def nms_boxes(boxes, iou_thresh: float = 0.45):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: -b[0])
    keep = []
    while boxes:
        best = boxes.pop(0)
        keep.append(best)
        rem = []
        bx1, by1, bx2, by2 = best[1], best[2], best[3], best[4]
        barea = max(1, (bx2 - bx1) * (by2 - by1))
        for other in boxes:
            ix1 = max(bx1, other[1])
            iy1 = max(by1, other[2])
            ix2 = min(bx2, other[3])
            iy2 = min(by2, other[4])
            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            inter = iw * ih
            oarea = max(1, (other[3] - other[1]) * (other[4] - other[2]))
            iou = inter / (barea + oarea - inter)
            if iou <= iou_thresh:
                rem.append(other)
        boxes = rem
    return keep


def check_person_zone(cx: float, w: float, h: float, y2: float):
    """Adjust these coordinates to match your camera's field of view (640x640)."""
    if y2 < 410:
        return f"far y2={int(y2)}"
    if y2 >= 460:
        min_h = 75 if y2 >= 580 else 140
        if w < 50 or h < min_h:
            return f"size={int(w)}x{int(h)}"
        return None
    if not (100 <= cx <= 480):
        return f"roi cx={int(cx)}"
    if w < 50 or h < 160:
        return f"size={int(w)}x{int(h)}"
    return None


def is_exit_position(cx: float, y2: float) -> bool:
    return cx >= 470 or cx <= 130 or y2 <= 435


def run_stream() -> None:
    global last_person_trigger, last_sent_count, last_dog_trigger
    global person_present, last_person_seen, last_person_cx, last_person_y2

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel", "error",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-rtsp_transport", "tcp",
        "-i", RTSP_URL,
        "-vf", f"fps={FPS},scale=640:640",
        "-f", "rawvideo",
        "-pix_fmt", "rgb24",
        "pipe:1",
    ]
    print(f"[{time.strftime('%H:%M:%S')}] Connecting to {RTSP_URL}...", flush=True)
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    assert proc.stdout is not None
    frames = 0
    prev_gray = None
    try:
        while True:
            raw = read_exact_timeout(proc.stdout, FRAME_BYTES, FRAME_TIMEOUT_SEC)
            if raw == "TIMEOUT":
                print(f"[{time.strftime('%H:%M:%S')}] Frame read timeout ({FRAME_TIMEOUT_SEC}s), reconnecting...", flush=True)
                break
            if raw is None:
                err = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
                print(f"[{time.strftime('%H:%M:%S')}] Stream ended (frames={frames}): {err}", flush=True)
                break
            frames += 1
            if frames == 1:
                print(f"[{time.strftime('%H:%M:%S')}] First frame received, detection active.", flush=True)

            img = np.frombuffer(raw, dtype=np.uint8).reshape(640, 640, 3)
            gray = img.mean(axis=2)
            if prev_gray is None:
                prev_gray = gray
                continue

            now = time.time()
            blob = np.transpose(img, (2, 0, 1))[None, ...].astype(np.float32) / 255.0
            preds = sess.run([out_name], {in_name: blob})[0][0]  # (84, 8400)

            # 1. Person detection (COCO class 0 -> row 4) with NMS counting
            p_scores = preds[4, :]
            p_idxs = np.where(p_scores >= PERSON_CONF)[0]
            zone_candidates = []
            best_skip = None
            for i in p_idxs:
                cx, cy, w, h = float(preds[0, i]), float(preds[1, i]), float(preds[2, i]), float(preds[3, i])
                x1 = max(0, int(cx - w / 2))
                y1 = max(0, int(cy - h / 2))
                x2 = min(640, int(cx + w / 2))
                y2 = min(640, int(cy + h / 2))
                conf = float(p_scores[i])
                diff = float(np.mean(np.abs(gray[y1:y2, x1:x2] - prev_gray[y1:y2, x1:x2])))
                reason = check_person_zone(cx, w, h, y2)
                if reason is None:
                    zone_candidates.append((conf, x1, y1, x2, y2, cx, w, h, diff))
                else:
                    if best_skip is None or conf > best_skip[0]:
                        best_skip = (conf, f"{reason} conf={conf:.2f} cx={int(cx)} size={int(w)}x{int(h)} y2={int(y2)} mot={diff:.1f}")

            unique_persons = nms_boxes(zone_candidates, NMS_IOU_THRESH)
            if unique_persons:
                person_in_zone_now = True
                last_person_seen = now
                top = unique_persons[0]
                last_person_cx = top[5]
                last_person_y2 = top[4]
                moving_persons = [b for b in unique_persons if b[8] >= MOTION_DIFF_THRESH]
                if moving_persons:
                    count = len(unique_persons)
                    person_present = True
                    count_jumped = (count > 1 and last_sent_count <= 1)
                    if count_jumped or (now - last_person_trigger >= DEBOUNCE_SEC):
                        last_person_trigger = now
                        last_sent_count = count
                        call_hc3(
                            HC3_PERSON_TRIGGER,
                            f"PERSON(x{count}) conf={top[0]:.2f} cx={int(top[5])} size={int(top[6])}x{int(top[7])} y2={int(top[4])} mot={top[8]:.1f}",
                            args=[count],
                        )
            else:
                person_in_zone_now = False
                if best_skip is not None:
                    log_skip(best_skip[1])

            if person_present and not person_in_zone_now and (now - last_person_seen >= EXIT_ABSENCE_SEC):
                person_present = False
                last_sent_count = 0
                if is_exit_position(last_person_cx, last_person_y2):
                    call_hc3(HC3_PERSON_CLEAR, f"EXIT cx={int(last_person_cx)} y2={int(last_person_y2)}")

            # 2. Dog detection (COCO class 16 -> row 20)
            if HC3_DOG_ID:
                d_scores = preds[20, :]
                d_idxs = np.where(d_scores >= DOG_CONF)[0]
                if len(d_idxs) > 0:
                    best_dog = None
                    for i in d_idxs:
                        cx, cy, w, h = float(preds[0, i]), float(preds[1, i]), float(preds[2, i]), float(preds[3, i])
                        x1 = max(0, int(cx - w / 2))
                        y1 = max(0, int(cy - h / 2))
                        x2 = min(640, int(cx + w / 2))
                        y2 = min(640, int(cy + h / 2))
                        if y2 < 410 or w < 40 or h < 40:
                            continue
                        diff = float(np.mean(np.abs(gray[y1:y2, x1:x2] - prev_gray[y1:y2, x1:x2])))
                        if diff >= MOTION_DIFF_THRESH:
                            conf = float(d_scores[i])
                            if best_dog is None or conf > best_dog[0]:
                                best_dog = (conf, cx, w, h, y2, diff)
                    if best_dog is not None and now - last_dog_trigger >= DEBOUNCE_SEC:
                        last_dog_trigger = now
                        conf, cx, w, h, y2, diff = best_dog
                        call_hc3(HC3_DOG_TRIGGER, f"DOG conf={conf:.2f} cx={int(cx)} size={int(w)}x{int(h)} y2={int(y2)} mot={diff:.1f}")

            prev_gray = gray
    finally:
        proc.kill()
        proc.wait()


def main() -> None:
    while True:
        try:
            run_stream()
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] Loop error: {e}", file=sys.stderr, flush=True)
        time.sleep(3)


if __name__ == "__main__":
    main()
