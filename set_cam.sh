#!/usr/bin/env bash
set -e

DEV="${1:-/dev/video4}"

v4l2-ctl -d "$DEV" --set-ctrl=auto_exposure=1
v4l2-ctl -d "$DEV" --set-ctrl=exposure_dynamic_framerate=0
v4l2-ctl -d "$DEV" --set-ctrl=exposure_time_absolute=50
v4l2-ctl -d "$DEV" --set-ctrl=gain=0
v4l2-ctl -d "$DEV" --set-ctrl=gamma=72
v4l2-ctl -d "$DEV" --set-ctrl=white_balance_automatic=0
v4l2-ctl -d "$DEV" --set-ctrl=white_balance_temperature=4600
v4l2-ctl -d "$DEV" --set-ctrl=backlight_compensation=0
v4l2-ctl -d "$DEV" --set-ctrl=brightness=0
v4l2-ctl -d "$DEV" --set-ctrl=contrast=32
v4l2-ctl -d "$DEV" --set-ctrl=saturation=64
v4l2-ctl -d "$DEV" --set-ctrl=sharpness=3

echo "Letting camera auto-set exposure and white balance..."
v4l2-ctl -d "$DEV" --set-ctrl=auto_exposure=3
v4l2-ctl -d "$DEV" --set-ctrl=white_balance_automatic=1

sleep 3

echo "Auto-set values before freeze:"
v4l2-ctl -d "$DEV" --get-ctrl=exposure_time_absolute,gain,gamma,brightness,contrast,white_balance_temperature

echo "Freezing exposure and white balance..."
v4l2-ctl -d "$DEV" --set-ctrl=auto_exposure=1
v4l2-ctl -d "$DEV" --set-ctrl=white_balance_automatic=0

v4l2-ctl -d "$DEV" --list-ctrls
