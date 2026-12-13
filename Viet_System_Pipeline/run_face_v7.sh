#!/bin/bash
set -e

PROJECT="$HOME/face_ai_project"
RUNTIME="$PROJECT/07_RUNTIME"
OPENCV="$HOME/opencv48_inspect/extracted/OpenCV-4.8.0-aarch64"

cd "$RUNTIME"

source "$HOME/projects/air_drawing/.venv/bin/activate"

export LD_LIBRARY_PATH="$OPENCV/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$OPENCV/lib/python3.6/site-packages:/usr/lib/python3.6/dist-packages:$RUNTIME/inference:$RUNTIME:$PYTHONPATH"

export DISPLAY=:0
if [ -f /tmp/tuan-face.Xauthority ]; then
    export XAUTHORITY=/tmp/tuan-face.Xauthority
fi

echo "========== FACE RECOGNITION V7 =========="
echo "Python: $(python3 --version)"
echo "Runtime: $RUNTIME"
echo "OpenCV: $(python3 -c 'import cv2; print(cv2.__version__)')"
echo "Motor: NullMotor (TEST ONLY)"
echo "Press Ctrl+C to stop."
echo "========================================="

exec python3 -u recognize_camera_multiface_antispoof_v7.py
