# Xiaomi Camera (C200 / Chuangmi) as a Smart Motion Sensor for Fibaro HC3

[Wersja polska (README.md)](./README.md)

This project turns a **Xiaomi Smart Camera C200** (`chuangmi.camera.046c04` and related `chuangmi.camera.*` models without native RTSP) into a fast, local motion sensor for **Fibaro Home Center 3 (HC3)** powered by **YOLOv8n (ONNX)** object detection:

- **Separate Person & Dog sensors** — pets can either be ignored or trigger their own HC3 virtual sensor.
- **Multi-person counting (NMS)** — counts people in the zone and can turn on a second light when `> 1` person is present.
- **Distance & Zone (ROI) filtering** — ignores people visible through open doorways into adjacent rooms.
- **Motion gate** — static objects (coats on a rack or someone sitting still in the background) do not cause repeated false triggers.
- **Fast turn-off on exit** — when a person leaves the corridor toward an exit edge, the light turns off after `10s` instead of waiting the full `60s` timeout.
- **Night dimming in HC3** — turns the dimmer on at `25%` between `23:00–05:59` and `99%` during the day.
- **Optional local NAS (Samba)** — local recording archive with an automatic `50 GiB` storage cap.

---

## Architecture

```text
[Xiaomi C200 Camera]
   │  (local P2P CS2/miss — requires same L2/L3 subnet)
   ▼
[go2rtc (RTSP relay)] ──► rtsp://<RELAY_IP>:8554/corridor
   │
   ▼  (TCP, 3 fps, low-delay)
[detector.py (ffmpeg + YOLOv8n ONNX)]
   ├── class 0 (person) in zone + motion ──► POST /api/devices/<PERSON_ID>/action/triggerMotion
   ├── exit detected                     ──► POST /api/devices/<PERSON_ID>/action/clearMotion
   └── class 16 (dog) in zone + motion   ──► POST /api/devices/<DOG_ID>/action/triggerMotion
```

> **Important Xiaomi `CS2/miss` network limitation:**
> `chuangmi.camera.046c04` refuses local P2P connections originating from a different subnet (even with NAT). Therefore, **`go2rtc` must run on a host inside the same subnet/VLAN as the camera**, while `detector.py` can run on any stronger host across your LAN over standard TCP/RTSP (`:8554`).

---

## Requirements

1. **Fibaro Home Center 3** (HC3) with local REST API access.
2. **A `go2rtc` relay host** in the same subnet as the camera (e.g., Raspberry Pi / Debian — uses ~1% CPU with no video decoding).
3. **A detection host (`detector.py`)** running Python 3.10+ (can be the same host or a separate Linux/macOS machine — ~3–4% total CPU on a Core i7 at 3 fps).

---

## Step 1: RTSP Relay (`go2rtc`)

1. Download `go2rtc` from [AlexxIT/go2rtc](https://github.com/AlexxIT/go2rtc/releases).
2. Copy `relay/go2rtc.example.yaml` to `go2rtc.yaml` and run it:
   ```bash
   ./go2rtc -config go2rtc.yaml
   ```
3. Open `http://<RELAY_IP>:1984/add.html` in your browser, select **Xiaomi**, and sign in via **QR code** using the Mi Home app (also works for Google-linked Xiaomi accounts without sharing your password).
4. Copy the generated `xiaomi://...` URI from `/api/xiaomi?id=<YOUR_ID>&region=de` into `streams:` in `go2rtc.yaml` (append `&subtype=1`).
5. On Linux, install it as a systemd service using `relay/go2rtc.service`.

---

## Step 2: Fibaro HC3 QuickApps & Scene

1. In HC3, create two **`com.fibaro.motionSensor`** QuickApps:
   - **Person sensor:** paste `fibaro/quickapp_person.lua` and add a QuickApp variable `autoResetSec = 50`.
   - **Dog sensor (optional):** paste `fibaro/quickapp_dog.lua` and add a QuickApp variable `autoResetSec = 15`.
2. Create a Lua scene using `fibaro/scene_corridor_light.lua`:
   - Trigger: Person QuickApp device, property `value`, operator `anyValue`.
   - Update `lightId` and `sensorId` to match your HC3 device IDs.

---

## Step 3: Object Detector (`detector.py`)

1. Create a virtual environment and install binary wheels:
   ```bash
   python3 -m venv venv
   ./venv/bin/pip install --only-binary=:all: -r detector/requirements.txt
   ```
2. Download a `yolov8n.onnx` model (COCO 80 classes, ~12 MB) into your working directory.
3. Copy `.env.example` to `.env` and fill in your HC3 credentials and `RTSP_URL`:
   ```bash
   cp .env.example .env
   ```
4. Tune `check_person_zone` and `is_exit_position` in `detector/detector.py` to match your camera's `640x640` view.
5. Test run:
   ```bash
   ./venv/bin/python detector/detector.py
   ```
6. On macOS, you can run it as a background `LaunchAgent` using `detector/com.example.xiaomi-person-detector.plist`.

---

## Step 4 (Optional): Local Samba NAS for Camera Recordings

If you also want local video archiving:

1. Install Samba and add the share from `nas/smb.conf.snippet` (`server min protocol = NT1` and `ntlm auth = ntlmv1-permitted` improve compatibility with Xiaomi cameras).
2. Enable *NAS Network Storage* in the Mi Home app and point it to the `xiaomi_nas` share.
3. Copy `nas/xiaomi-nas-cleanup.py` to `/etc/cron.hourly/xiaomi-nas-cleanup` (`chmod +x`) to enforce a `50 GiB` cap by removing the oldest `YYYYMMDDHH` folders.
