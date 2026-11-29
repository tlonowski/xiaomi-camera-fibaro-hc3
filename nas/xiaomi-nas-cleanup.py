#!/usr/bin/env python3
"""Keep Xiaomi NAS recordings under MAX_BYTES by deleting oldest YYYYMMDDHH folders."""
import os
import shutil

BASE = "/srv/xiaomi_nas/xiaomi_camera_videos"
MAX_BYTES = 50 * 1024 * 1024 * 1024  # 50 GiB

if not os.path.isdir(BASE):
    raise SystemExit(0)

folders = []
total_bytes = 0

for cam in os.listdir(BASE):
    cam_dir = os.path.join(BASE, cam)
    if not os.path.isdir(cam_dir):
        continue
    for hour in os.listdir(cam_dir):
        hour_dir = os.path.join(cam_dir, hour)
        if not os.path.isdir(hour_dir):
            continue
        size = 0
        for root, _, files in os.walk(hour_dir):
            for f in files:
                fp = os.path.join(root, f)
                try:
                    size += os.path.getsize(fp)
                except OSError:
                    pass
        folders.append((hour, hour_dir, size))
        total_bytes += size

folders.sort(key=lambda x: x[0])
for hour, hour_dir, size in folders:
    if total_bytes <= MAX_BYTES:
        break
    shutil.rmtree(hour_dir, ignore_errors=True)
    total_bytes -= size
