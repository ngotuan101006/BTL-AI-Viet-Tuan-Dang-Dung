import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn
import cv2


class ThreadingHTTPServer(ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


HTML_PAGE = """<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <title>Jetson Nano - Multi-Face Anti-Spoof & Air-Drawing</title>
  <style>
    body { background: #111; color: #eee; font-family: Arial, sans-serif; text-align: center; margin: 0; padding: 12px; }
    h2 { margin: 8px 0 12px; color: #4ade80; }
    img { max-width: 96vw; max-height: 85vh; border: 2px solid #333; border-radius: 8px; }
  </style>
</head>
<body>
  <h2>Multi-Face Anti-Spoof + Multi-User Air-Drawing (Port 5000)</h2>
  <img src="/video_feed" />
</body>
</html>
"""


class WebPreviewServer(object):
    def __init__(self, host="0.0.0.0", port=5000, jpeg_quality=70):
        self.host = host
        self.port = port
        self.jpeg_quality = jpeg_quality
        self._lock = threading.Lock()
        self._latest_jpg = None
        self._frame_id = 0
        self._stop = threading.Event()
        self._server = None
        self._thread = None

    def update_frame(self, frame_bgr):
        if frame_bgr is None:
            return
        h, w = frame_bgr.shape[:2]
        if w > 960:
            scale = 960.0 / float(w)
            frame_bgr = cv2.resize(frame_bgr, (960, int(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            with self._lock:
                self._latest_jpg = buf.tobytes()
                self._frame_id += 1

    def start(self):
        parent = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def do_GET(self):
                if self.path == "/" or self.path.startswith("/?"):
                    body = HTML_PAGE.encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(body)
                elif self.path.startswith("/video_feed"):
                    self.send_response(200)
                    self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Connection", "close")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()
                    last_sent_id = -1
                    try:
                        while not parent._stop.is_set():
                            with parent._lock:
                                jpg = parent._latest_jpg
                                fid = parent._frame_id
                            if jpg is not None and fid != last_sent_id:
                                header = (
                                    "--frame\r\n"
                                    "Content-Type: image/jpeg\r\n"
                                    "Content-Length: {}\r\n\r\n"
                                ).format(len(jpg)).encode("ascii")
                                self.wfile.write(header)
                                self.wfile.write(jpg)
                                self.wfile.write(b"\r\n")
                                self.wfile.flush()
                                last_sent_id = fid
                            time.sleep(0.03)
                    except Exception:
                        pass
                else:
                    self.send_error(404)

            def log_message(self, format, *args):
                return

        self._server = ThreadingHTTPServer((self.host, self.port), Handler)
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        print("[WEB PREVIEW] Dang phat truc tiep tai http://192.168.1.45:{}".format(self.port), flush=True)

    def close(self):
        self._stop.set()
