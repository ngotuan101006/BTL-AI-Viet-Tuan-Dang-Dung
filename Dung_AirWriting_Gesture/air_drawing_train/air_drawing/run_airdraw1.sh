#!/bin/bash
set -e

PROJECT="$HOME/projects/air_drawing"
OPENCV="$HOME/opencv48_inspect/extracted/OpenCV-4.8.0-aarch64"
VENV="$PROJECT/.venv"
GDM_AUTH="/run/user/120/gdm/Xauthority"

cd "$PROJECT"

# 1. Man hinh HDMI cuc bo cua Jetson
export DISPLAY=:0

if ! sudo test -r "$GDM_AUTH"; then
    echo "ERROR: Khong doc duoc GDM Xauthority."
    exit 1
fi

AUTH_TMP=$(mktemp)
cleanup() {
    rm -f "$AUTH_TMP"
}
trap cleanup EXIT

sudo install -m 600 -o "$(id -u)" -g "$(id -g)" \
    "$GDM_AUTH" "$AUTH_TMP"

export XAUTHORITY="$AUTH_TMP"

if ! xdpyinfo >/dev/null 2>&1; then
    echo "ERROR: Khong truy cap duoc man hinh Jetson tai DISPLAY=:0."
    exit 1
fi

# Bao cho Python giu nguyen X11 (tranh bi xoa XAUTHORITY)
export AIRDRAW_GUI_DISPLAY="$DISPLAY"
export AIRDRAW_GUI_XAUTHORITY="$XAUTHORITY"
export AIRDRAW_GUI_XAUTHORITY_SET=1

# 2. Hieu nang toi da cho Jetson (bo qua neu khong ho tro)
sudo nvpmodel -m 0 >/dev/null 2>&1 && echo "POWER: nvpmodel MAXN" || echo "POWER: bo qua nvpmodel"
sudo jetson_clocks >/dev/null 2>&1 && echo "POWER: jetson_clocks ON" || echo "POWER: bo qua jetson_clocks"

# 3. OpenCV & RTSP (do tre thap)
export PYTHONPATH="$OPENCV/lib/python3.6/site-packages:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$OPENCV/lib:${LD_LIBRARY_PATH:-}"
export OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
export AIRDRAW_RTSP="${AIRDRAW_RTSP:-rtsp://admin:NWKGIC@192.168.1.198:554/h264/ch1/sub/av_stream}"
export AIRDRAW_MODEL_COMPLEXITY="${AIRDRAW_MODEL_COMPLEXITY:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

echo "DISPLAY: $DISPLAY (HDMI / LOCAL X11)"
echo "CAMERA: EZVIZ Sub-stream (192.168.1.198)"

# 4. Chay (ho tro -p P01 -l D)
"$VENV/bin/python" collect_airdraw1.py "$@"