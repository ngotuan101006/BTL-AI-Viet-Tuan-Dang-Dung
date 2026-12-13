#!/bin/bash
set -e
PROJECT="$HOME/projects/air_drawing"
OPENCV="$HOME/opencv48_inspect/extracted/OpenCV-4.8.0-aarch64"
VENV="$PROJECT/.venv"
cd "$PROJECT"

sudo nvpmodel -m 0 >/dev/null 2>&1 || true
sudo jetson_clocks >/dev/null 2>&1 || true

export PYTHONPATH="$OPENCV/lib/python3.6/site-packages:${PYTHONPATH:-}"
export LD_LIBRARY_PATH="$OPENCV/lib:${LD_LIBRARY_PATH:-}"
export OPENCV_FFMPEG_CAPTURE_OPTIONS="rtsp_transport;tcp|fflags;nobuffer|flags;low_delay"
export AIRDRAW_RTSP="${AIRDRAW_RTSP:-rtsp://admin:NWKGIC@192.168.1.198:554/h264/ch1/sub/av_stream}"
export AIRDRAW_MODEL_COMPLEXITY="${AIRDRAW_MODEL_COMPLEXITY:-0}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export AIRDRAW_WEB_PORT="${AIRDRAW_WEB_PORT:-5000}"
export AIRDRAW_JPEG_QUALITY="${AIRDRAW_JPEG_QUALITY:-75}"

JETSON_IP=$(hostname -I | awk '{print $1}')
echo "WEB STREAM: http://${JETSON_IP}:${AIRDRAW_WEB_PORT}"

"$VENV/bin/python" recognize_airdraw_web.py "$@"
