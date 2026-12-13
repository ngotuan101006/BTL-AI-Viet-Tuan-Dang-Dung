"""Ma lenh thay cho tung chu cai: moi chu = 2 byte (thay cho truoc)."""
import time
from collections import deque

# 5CAC 2832 EC5F E3A0  ->  D, T, Z, B
LETTER_CODES = {
    "D": bytes([0x5C, 0xAC]),
    "T": bytes([0x28, 0x32]),
    "Z": bytes([0xEC, 0x5F]),
    "B": bytes([0xE3, 0xA0]),
}


class LogSink(object):
    """Dau ra tam thoi: chi in ra man hinh. Sau nay thay bang SpiSink co cung ham send()."""

    def __init__(self, history=20):
        self.history = deque(maxlen=history)

    def send(self, letter, code, track_id, name):
        line = "[SINK] {} -> {} | track={} name={}".format(
            letter, code.hex().upper(), track_id, name
        )
        self.history.append((time.time(), letter, code))
        print(line, flush=True)
        return True

    def close(self):
        pass