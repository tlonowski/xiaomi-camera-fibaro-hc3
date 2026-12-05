#!/usr/bin/env python3
import base64
import collections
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

RTSP_URL = os.environ.get("RTSP_URL", "rtsp://127.0.0.1:8554/corridor")
MODEL_PATH = os.environ.get("MODEL_PATH", "./yolov8s.onnx")

HC3_BASE_URL = os.environ.get("HC3_BASE_URL", "https://192.168.1.10").rstrip("/")
HC3_PERSON_ID = os.environ.get("HC3_PERSON_DEVICE_ID", "1412")
HC3_DOG_ID = os.environ.get("HC3_DOG_DEVICE_ID", "1413")
HC3_LUX_ID = os.environ.get("HC3_LUX_DEVICE_ID", "1415")
HC3_KITCHEN_SCENE = os.environ.get("HC3_KITCHEN_SCENE_ID", "396")
HC3_LIVING_SCENE = os.environ.get("HC3_LIVING_SCENE_ID", "397")
HC3_PERSON_TRIGGER = f"{HC3_BASE_URL}/api/devices/{HC3_PERSON_ID}/action/triggerMotion"
HC3_PERSON_CLEAR = f"{HC3_BASE_URL}/api/devices/{HC3_PERSON_ID}/action/clearMotion"
HC3_DOG_TRIGGER = f"{HC3_BASE_URL}/api/devices/{HC3_DOG_ID}/action/triggerMotion"
HC3_LUX_SET = f"{HC3_BASE_URL}/api/devices/{HC3_LUX_ID}/action/setLux"
HC3_PREDICT_KITCHEN = f"{HC3_BASE_URL}/api/scenes/{HC3_KITCHEN_SCENE}/execute"
HC3_PREDICT_LIVING = f"{HC3_BASE_URL}/api/scenes/{HC3_LIVING_SCENE}/execute"
HC3_USER = os.environ.get("HC3_USER", "admin")
HC3_PASS = os.environ.get("HC3_PASS", "CHANGE_ME")

FPS = 6
PERSON_CONF = 0.55
DOG_CONF = 0.50
DOG_MIN_W = 80
DOG_MIN_H = 50
DOG_MIN_AREA = 4500
DOG_MOTION_THRESH = 7.0
NMS_IOU_THRESH = 0.40
MOTION_DIFF_THRESH = 2.2
DEBOUNCE_SEC = 3.0
PREDICT_DEBOUNCE_SEC = 15.0
EXIT_ABSENCE_SEC = 2.5
LUX_INTERVAL_SEC = 30.0
FRAME_TIMEOUT_SEC = 12.0
FRAME_BYTES = 640 * 640 * 3

ctx = ssl.create_default_context()
ctx.check_hostname = False
ctx.verify_mode = ssl.CERT_NONE
auth = base64.b64encode(f"{HC3_USER}:{HC3_PASS}".encode()).decode()

opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
opts.inter_op_num_threads = 1
sess = ort.InferenceSession(MODEL_PATH, sess_options=opts, providers=["CPUExecutionProvider"])
in_name = sess.get_inputs()[0].name
out_name = sess.get_outputs()[0].name

ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
last_person_trigger = 0.0
last_sent_count = 0
multi_streak = 0
last_dog_trigger = 0.0
last_skip_log = 0.0
active_until = 0.0
last_lux_sent = 0.0
last_lux_val = -1.0
last_predict_kitchen = 0.0
last_predict_living = 0.0

person_present = False
last_person_seen = 0.0
last_person_cx = 320.0
last_person_y2 = 420.0
track_history = collections.deque(maxlen=12)  # (ts, cx, y2)

def call_hc3(url: str, label: str, args=None):
    payload = json.dumps({"args": args or []}).encode() if args is not None else b"{}"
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

def log_skip(msg: str):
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

def nms_boxes(boxes, iou_thresh=0.40):
    if not boxes:
        return []
    boxes = sorted(boxes, key=lambda b: -b[0])
    keep = []
    while boxes:
        best = boxes.pop(0)
        keep.append(best)
        rem = []
        bx1, by1, bx2, by2, bcx = best[1], best[2], best[3], best[4], best[5]
        barea = max(1, (bx2 - bx1) * (by2 - by1))
        for other in boxes:
            ox1, oy1, ox2, oy2, ocx = other[1], other[2], other[3], other[4], other[5]
            ix1 = max(bx1, ox1)
            iy1 = max(by1, oy1)
            ix2 = min(bx2, ox2)
            iy2 = min(by2, oy2)
            iw = max(0, ix2 - ix1)
            ih = max(0, iy2 - iy1)
            inter = iw * ih
            oarea = max(1, (ox2 - ox1) * (oy2 - oy1))
            iou = inter / (barea + oarea - inter)
            ios = inter / min(barea, oarea)
            same_column = (abs(bcx - ocx) < 45 and ih > 0)
            if iou <= iou_thresh and ios < 0.55 and not same_column:
                rem.append(other)
        boxes = rem
    return keep

def get_motion_vector(now: float, cx: float, y2: float):
    """Return (dx, dy) compared to ~0.35-0.8s ago for the same person."""
    for ts, pcx, py2 in track_history:
        dt = now - ts
        if 0.25 <= dt <= 0.90 and abs(cx - pcx) < 120:
            return (cx - pcx, y2 - py2)
    return (0.0, 0.0)

def check_person_zone(cx: float, w: float, h: float, y2: float, dy: float = 0.0):
    # 1. Front door (left, behind aquarium)
    if cx < 120:
        if y2 < 260:
            return f"far_left y2={int(y2)}"
        if w < 40 or h < 65:
            return f"size={int(w)}x{int(h)}"
        return None
    # 2. Son room door (far right)
    if cx >= 515:
        if y2 < 320:
            return f"far_right y2={int(y2)}"
        min_h = 45 if y2 >= 455 else 70
        if w < 45 or h < min_h:
            return f"size={int(w)}x{int(h)}"
        return None
    # 3. Kitchen doorway: allow early if walking out toward corridor (dy >= 8 at y2 >= 245)
    if cx < 300:
        if y2 < 245 or (y2 < 275 and dy < 8.0):
            return f"kitchen y2={int(y2)}"
    # 4. Living room doorway: allow early if walking out toward corridor (dy >= 8 at y2 >= 310)
    else:
        if y2 < 310 or (y2 < 350 and dy < 8.0):
            return f"living y2={int(y2)}"
    # 5. Corridor floor
    min_h = 45 if y2 >= 455 else 70
    if w < 45 or h < min_h:
        return f"size={int(w)}x{int(h)}"
    return None

def is_exit_position(cx: float, y2: float) -> bool:
    return cx >= 470 or cx <= 130 or y2 <= 385

def run_stream():
    global last_person_trigger, last_sent_count, multi_streak, last_dog_trigger, active_until
    global last_lux_sent, last_lux_val, last_predict_kitchen, last_predict_living
    global person_present, last_person_seen, last_person_cx, last_person_y2
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel", "error",
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-probesize", "32",
        "-analyzeduration", "0",
        "-flush_packets", "1",
        "-rtsp_transport", "tcp",
        "-i", RTSP_URL,
        "-vf", f"fps={FPS},scale=640:360,pad=640:640:0:140",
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
                print(f"[{time.strftime('%H:%M:%S')}] First frame received (yolov8s 16:9 + predict), detection active.", flush=True)
            img = np.frombuffer(raw, dtype=np.uint8).reshape(640, 640, 3)
            gray = img.mean(axis=2)
            if prev_gray is None:
                prev_gray = gray
                continue

            now = time.time()
            if now - last_lux_sent >= LUX_INTERVAL_SEC:
                lux = round(float(gray[140:500, :].mean()), 1)
                if abs(lux - last_lux_val) >= 2.0 or (now - last_lux_sent >= 120.0):
                    last_lux_sent = now
                    last_lux_val = lux
                    call_hc3(HC3_LUX_SET, f"LUX {lux}", args=[lux])

            motion_ratio = float(np.mean(np.abs(gray[180:500, :] - prev_gray[180:500, :]) > 20.0))
            if motion_ratio >= 0.005:
                active_until = now + 3.5

            if now > active_until and not person_present:
                prev_gray = gray
                continue

            blob = np.transpose(img, (2, 0, 1))[None, ...].astype(np.float32) / 255.0
            preds = sess.run([out_name], {in_name: blob})[0][0]

            p_scores = preds[4, :]
            p_idxs = np.where(p_scores >= PERSON_CONF)[0]
            all_persons = []
            for i in p_idxs:
                cx, cy, w, h = float(preds[0, i]), float(preds[1, i]), float(preds[2, i]), float(preds[3, i])
                x1 = max(0, int(cx - w / 2))
                y1 = max(140, int(cy - h / 2))
                x2 = min(640, int(cx + w / 2))
                y2 = min(500, int(cy + h / 2))
                conf = float(p_scores[i])
                diff = float(np.mean(np.abs(gray[y1:y2, x1:x2] - prev_gray[y1:y2, x1:x2]))) if (y2 > y1 and x2 > x1) else 0.0
                all_persons.append((conf, x1, y1, x2, y2, cx, w, h, diff))

            all_persons = nms_boxes(all_persons, NMS_IOU_THRESH)
            zone_persons = []
            best_skip = None
            for b in all_persons:
                conf, x1, y1, x2, y2, cx, w, h, diff = b
                dx, dy = get_motion_vector(now, cx, y2)
                reason = check_person_zone(cx, w, h, y2, dy)
                if reason is None:
                    zone_persons.append((b, dx, dy))
                else:
                    if best_skip is None or conf > best_skip[0]:
                        best_skip = (conf, f"{reason} conf={conf:.2f} cx={int(cx)} size={int(w)}x{int(h)} y2={int(y2)} mot={diff:.1f}")

            if zone_persons:
                person_in_zone_now = True
                last_person_seen = now
                top, top_dx, top_dy = zone_persons[0]
                last_person_cx = top[5]
                last_person_y2 = top[4]
                track_history.append((now, top[5], top[4]))

                # Forward movement prediction: corridor -> kitchen / living room
                if top[8] >= MOTION_DIFF_THRESH and top_dy <= -10.0:
                    if (100 <= top[5] < 290) and (270 <= top[4] <= 365) and (now - last_predict_kitchen >= PREDICT_DEBOUNCE_SEC):
                        last_predict_kitchen = now
                        call_hc3(HC3_PREDICT_KITCHEN, f"PREDICT KITCHEN dy={top_dy:.1f} cx={int(top[5])} y2={int(top[4])}")
                    elif (300 <= top[5] <= 500) and (325 <= top[4] <= 425) and (now - last_predict_living >= PREDICT_DEBOUNCE_SEC):
                        last_predict_living = now
                        call_hc3(HC3_PREDICT_LIVING, f"PREDICT LIVING dy={top_dy:.1f} cx={int(top[5])} y2={int(top[4])}")

                moving_persons = [b for b, _, _ in zone_persons if b[8] >= MOTION_DIFF_THRESH]
                if moving_persons:
                    raw_count = len(zone_persons)
                    if raw_count > 1:
                        multi_streak += 1
                    else:
                        multi_streak = 0
                    count = raw_count if (raw_count == 1 or multi_streak >= 2) else 1
                    person_present = True
                    count_jumped = (count > 1 and last_sent_count <= 1)
                    if count_jumped or (now - last_person_trigger >= DEBOUNCE_SEC):
                        last_person_trigger = now
                        last_sent_count = count
                        call_hc3(
                            HC3_PERSON_TRIGGER,
                            f"PERSON(x{count}) conf={top[0]:.2f} cx={int(top[5])} size={int(top[6])}x{int(top[7])} y2={int(top[4])} dy={top_dy:.1f} mot={top[8]:.1f}",
                            args=[count],
                        )
            else:
                person_in_zone_now = False
                multi_streak = 0
                if best_skip is not None:
                    log_skip(best_skip[1])

            if person_present and not person_in_zone_now and (now - last_person_seen >= EXIT_ABSENCE_SEC):
                person_present = False
                last_sent_count = 0
                multi_streak = 0
                track_history.clear()
                if is_exit_position(last_person_cx, last_person_y2):
                    call_hc3(HC3_PERSON_CLEAR, f"EXIT cx={int(last_person_cx)} y2={int(last_person_y2)}")

            d_scores = preds[20, :]
            d_idxs = np.where(d_scores >= DOG_CONF)[0]
            if len(d_idxs) > 0:
                best_dog = None
                for i in d_idxs:
                    cx, cy, w, h = float(preds[0, i]), float(preds[1, i]), float(preds[2, i]), float(preds[3, i])
                    x1 = max(0, int(cx - w / 2))
                    y1 = max(140, int(cy - h / 2))
                    x2 = min(640, int(cx + w / 2))
                    y2 = min(500, int(cy + h / 2))
                    if y2 < 326 or w < DOG_MIN_W or h < DOG_MIN_H or (w * h) < DOG_MIN_AREA:
                        continue
                    diff = float(np.mean(np.abs(gray[y1:y2, x1:x2] - prev_gray[y1:y2, x1:x2]))) if (y2 > y1 and x2 > x1) else 0.0
                    if diff >= DOG_MOTION_THRESH:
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

def main():
    while True:
        try:
            run_stream()
        except Exception as e:
            print(f"[{time.strftime('%H:%M:%S')}] Loop error: {e}", file=sys.stderr, flush=True)
        time.sleep(3)

if __name__ == "__main__":
    main()
