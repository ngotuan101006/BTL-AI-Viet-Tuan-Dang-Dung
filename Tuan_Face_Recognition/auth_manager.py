"""Quyet dinh track nao duoc phep dieu khieu + phat canh bao (fail-closed)."""
import threading


class AuthManager(object):

    def __init__(self, team_names=None, hold_sec=0.4, grace_sec=1.5,
                 alert_hold_sec=1.0, alert_repeat_sec=4.0):
        # team_names=None: moi ten khac UNKNOWN trong database deu la thanh vien
        self.team_names = set(team_names) if team_names else None
        self.hold_sec = hold_sec
        self.grace_sec = grace_sec
        self.alert_hold_sec = alert_hold_sec
        self.alert_repeat_sec = alert_repeat_sec

        self._lock = threading.Lock()
        self._state = {}

    def _is_member(self, name):
        if not name or name == "UNKNOWN":
            return False
        return self.team_names is None or name in self.team_names

    def update(self, now, infos):
        """infos: list dict {track_id, name, label, occluded}. Tra ve list su kien canh bao."""
        events = []
        seen = set()

        with self._lock:
            for info in infos:
                tid = info["track_id"]
                name = info.get("name")
                label = info.get("label")
                occluded = bool(info.get("occluded", False))
                seen.add(tid)

                st = self._state.setdefault(tid, {
                    "authorized": False, "ok_since": None, "last_ok": None,
                    "bad_kind": None, "bad_since": None, "last_alert": -1e9,
                    "name": name,
                })
                st["name"] = name

                member_real = (
                    self._is_member(name) and label == "REAL" and not occluded
                )

                if label == "SPOOF":
                    st["authorized"] = False
                    st["ok_since"] = None
                elif member_real:
                    if st["ok_since"] is None:
                        st["ok_since"] = now
                    st["last_ok"] = now
                    if now - st["ok_since"] >= self.hold_sec:
                        st["authorized"] = True
                else:
                    st["ok_since"] = None
                    if st["authorized"] and (
                        st["last_ok"] is None
                        or now - st["last_ok"] > self.grace_sec
                    ):
                        st["authorized"] = False

                # --- canh bao ---
                kind = None
                if label == "SPOOF":
                    kind = "SPOOF"
                elif label == "REAL" and not self._is_member(name):
                    kind = "UNKNOWN"

                if kind != st["bad_kind"]:
                    st["bad_kind"] = kind
                    st["bad_since"] = now if kind else None

                if (
                    kind is not None
                    and now - st["bad_since"] >= self.alert_hold_sec
                    and now - st["last_alert"] >= self.alert_repeat_sec
                ):
                    st["last_alert"] = now
                    events.append({
                        "kind": kind, "track_id": tid, "name": name
                    })

            for tid in list(self._state):
                if tid not in seen:
                    del self._state[tid]   # mat track => thu hoi quyen

        return events

    def is_authorized(self, track_id):
        with self._lock:
            st = self._state.get(track_id)
            return bool(st and st["authorized"])

    def authorized_ids(self):
        with self._lock:
            return {t for t, s in self._state.items() if s["authorized"]}

    def name_of(self, track_id):
        with self._lock:
            st = self._state.get(track_id)
            return st["name"] if st else None