"""
sis_server.py
═════════════════════════════════════════════════════════════════════
Flask backend for the Smart Inventory System dashboard (index.html).

This file is the ONE missing piece: index.html (the UI) talks to a
same-origin backend at http://localhost:5000 and calls a set of
/api/... endpoints. None of your original module files are changed —
this server imports them exactly as main.py does and drives the same
pipeline from web requests instead of the terminal menu.

What it gives you over the CLI:
  • The two OpenCV windows (face cam + shelf cam) are streamed into
    the browser instead, so the whole thing runs from one page.
  • The DroidCam IP can be changed at runtime from the Cameras page
    (POST /api/config/cameras) — no restart, no code edit. This is
    the "IP changes" problem solved.
  • Start/stop recognition+billing, enroll, view customers,
    transactions, detected items, live carts — all from the UI.

Run it from the project root (same folder as main.py):
    python sis_server.py
then open  http://localhost:5000  in your browser.
═════════════════════════════════════════════════════════════════════
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
os.environ["TF_CPP_MIN_LOG_LEVEL"]  = "3"

import time
import base64
import threading
import builtins
import datetime

import cv2
import logging
from flask import Flask, jsonify, request, send_from_directory

# Keep the terminal clean — drop Flask's per-request access log lines.
# You'll still see camera/pipeline/billing messages and errors.
logging.getLogger("werkzeug").setLevel(logging.ERROR)

try:
    from flask_cors import CORS
    _HAS_CORS = True
except Exception:
    _HAS_CORS = False

# ── Headless face cam: the UI replaces the OpenCV window, so tell
#    face_engine not to open its own cv2 window. We set this BEFORE
#    constructing any FaceEngine. (No edit to face_engine.py — we
#    just flip its module-level flag.) ──
import m2.face_engine as face_engine
# Keep the engine's display path ON — we redirect its cv2 window to the
# browser (see _install_cv2_redirect). This also enables its Q-to-quit
# path, which we use for a clean stop.
face_engine.SHOW_WINDOW = True

# Recognition sensitivity. The stock 0.60 / 0.65 cutoffs reject borderline-
# but-correct matches; these slightly more permissive defaults let the
# system lock onto a known face. Adjustable live from the dashboard.
RECOG_THRESHOLD_DEFAULT = 0.50   # per-frame match cutoff
VOTE_FLOOR_DEFAULT      = 0.55   # average-of-winning-votes cutoff

def _apply_recognition_tuning(threshold=None, floor=None):
    if threshold is not None:
        face_engine.RECOGNITION_THRESHOLD = float(threshold)
    if floor is not None:
        face_engine.VOTE_CONFIDENCE_FLOOR = float(floor)
    return face_engine.RECOGNITION_THRESHOLD, face_engine.VOTE_CONFIDENCE_FLOOR

_apply_recognition_tuning(RECOG_THRESHOLD_DEFAULT, VOTE_FLOOR_DEFAULT)

# ── Original project modules (same imports main.py uses) ──
from services.enrollment_manager import startup, generate_staff_id
from camera_stream import CameraStream
from face_db import (
    get_all_customers, delete_customer, customer_exists,
    rename_unknown_customer,
)
from embedding_loader import remove_embedding_from_memory
from enrollment import enrollment as enr   # reuse its phases for in-browser capture
from m2.access_controller import AccessController
from m4.price_catalog import PRICES, get_price
from m4.excel_logger import log_item_event
from station_bridge import StationBridge

HERE       = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "m4", "best.pt")

# Default tripwire x (matches main.py). Tune to your shelf framing.
# Tripwire position. The line is placed at this FRACTION of the actual
# frame width, so it stays on-screen on any camera resolution (a fixed
# pixel like 792 falls off a 640px webcam frame). 0.5 = centre.
# Lower = further left, higher = further right.
TRIPWIRE_FRACTION = 0.5
TRIPWIRE_LINE_X   = 792   # fallback only; overridden per-camera at runtime

app = Flask(__name__, static_folder=HERE)
if _HAS_CORS:
    CORS(app)


# ════════════════════════════════════════════════════════════════
#  SHARED STATE
# ════════════════════════════════════════════════════════════════
class State:
    def __init__(self):
        self.lock = threading.Lock()

        # Camera config (what the user typed on the Cameras page).
        # recognition_cam: "" / None -> laptop webcam 0, or a DroidCam URL.
        # detection_cam:   "" -> laptop webcam 1, "webcam:N" -> index N,
        #                  "webcam:99" -> off, or a DroidCam URL.
        self.recognition_cam = ""     # face camera source (UI field cfg-cam1)
        self.detection_cam   = ""     # shelf camera source (UI field cfg-cam2)

        # Latest JPEG frames (raw base64, no data-uri prefix) for the UI.
        self.recog_jpeg = None
        self.det_jpeg   = None
        self.recog_online = False
        self.det_online   = False

        # Rolling activity buffers shown on the dashboard.
        self.recognition_log = []     # {timestamp,event,name,customer_id,confidence}
        self.detected_items  = []     # {time,item,direction,customer_id,price,track_id}
        self.transactions    = []     # closed session summaries

        # Enrollment progress (polled by the UI).
        self.enrollment = {
            "running": False, "step": "idle", "message": "",
            "progress": 0, "error": None, "result": None,
        }

        # Diagnostics (printed by the pipeline watchdog).
        self.recog_frames = 0
        self.det_frames   = 0
        self.events_fired = 0
        self.item_events  = 0


STATE = State()
LOG_CAP = 200


def _push(buf, item):
    buf.append(item)
    if len(buf) > LOG_CAP:
        del buf[: len(buf) - LOG_CAP]


def _now():
    return datetime.datetime.now().strftime("%H:%M:%S")


def _resolve_cam(value, default_index):
    """
    Turn a UI camera string into something CameraStream understands.
      ""  / None        -> laptop webcam at `default_index`
      "webcam:N"        -> laptop webcam index N
      "http://..."      -> DroidCam / IP-camera URL (used as-is)
    """
    if value is None:
        return default_index
    value = str(value).strip()
    if value == "":
        return default_index
    if value.startswith("webcam:"):
        try:
            return int(value.split(":", 1)[1])
        except Exception:
            return default_index
    return value   # a URL


# ════════════════════════════════════════════════════════════════
#  cv2 → browser redirect
#  We run main.py's REAL loops (controller.run + bridge.run_item_
#  detection_loop) unchanged, and just intercept their OpenCV windows:
#  every cv2.imshow frame is routed to the dashboard instead of a popup,
#  and cv2.waitKey returns 'q' only when we want to stop (clean exit via
#  the loops' own Q-to-quit path). No GUI windows are ever created.
# ════════════════════════════════════════════════════════════════
_PIPELINE_STOP = threading.Event()
_cv2_imshow_orig  = cv2.imshow
_cv2_waitkey_orig = cv2.waitKey

def _cv2_imshow(winname, mat):
    w = str(winname)
    jpg = _encode(mat)
    if jpg is None:
        return
    if "Recognition" in w:
        STATE.recog_jpeg = jpg; STATE.recog_online = True
        STATE.recog_frames += 1
    elif "Item Detection" in w or "Shelf" in w:
        STATE.det_jpeg = jpg; STATE.det_online = True
        STATE.det_frames += 1
    # any other window (e.g. legacy enrollment) is simply ignored

def _cv2_waitkey(delay=1):
    try:
        if delay and delay > 0:
            time.sleep(min(int(delay), 30) / 1000.0)
    except Exception:
        pass
    return ord('q') if _PIPELINE_STOP.is_set() else -1

def _cv2_noop(*a, **k):
    return None

def _install_cv2_redirect():
    cv2.imshow            = _cv2_imshow
    cv2.waitKey           = _cv2_waitkey
    cv2.namedWindow       = _cv2_noop
    cv2.destroyWindow     = _cv2_noop
    cv2.destroyAllWindows = _cv2_noop
    cv2.setWindowProperty = _cv2_noop
    cv2.moveWindow        = _cv2_noop
    cv2.resizeWindow      = _cv2_noop


# ════════════════════════════════════════════════════════════════
#  PIPELINE  (runs main.py's real recognition + item loops)
# ════════════════════════════════════════════════════════════════
class Pipeline:
    """
    Runs the SAME pipeline as main.py's run_recognition():
      - bridge.run_item_detection_loop()  on a thread (item detection + billing)
      - controller.run()                  on a thread (face recognition + events)
    Their OpenCV windows are redirected to the browser. We do NOT
    reimplement any of their logic — that's why behaviour now matches
    the desktop/OpenCV version exactly.
    """
    def __init__(self):
        self.lock         = threading.Lock()
        self.running      = False
        self.controller   = None
        self.bridge       = None
        self._face_thread = None
        self._item_thread = None

    def start(self):
        with self.lock:
            if self.running:
                return False, "Recognition is already running."
            if STATE.enrollment.get("running"):
                return False, "Finish or stop enrollment before starting recognition."

            _PIPELINE_STOP.clear()
            recog_src = _resolve_cam(STATE.recognition_cam, 0)
            det_src   = _resolve_cam(STATE.detection_cam, 0)

            print("")
            print("=" * 56)
            print("[server] STARTING RECOGNITION + BILLING (real pipeline)")
            print(f"[server] Face camera  : {recog_src!r}")
            print(f"[server] Shelf camera : {det_src!r}")
            print("=" * 56)

            # Release the idle preview so the pipeline owns the cameras.
            PREVIEW.stop()
            STATE.recog_jpeg = STATE.det_jpeg = None

            # Adaptive tripwire: place it at the centre of the actual
            # shelf-frame width so it's on-screen and crossings fire.
            line_x = _probe_tripwire_x(det_src) or TRIPWIRE_LINE_X

            print("[server] Building StationBridge (loads YOLO best.pt)…")
            try:
                self.bridge = StationBridge(
                    item_model_path=MODEL_PATH,
                    item_camera_stream_url=det_src,
                    tripwire_line_x=line_x,
                )
                print(f"[server] Bridge ready. item_detection_available="
                      f"{self.bridge.item_detection_available}")
                print("[server] Building AccessController (loads face engine)…")
                self.controller = AccessController(
                    on_event=self._on_event,
                    stream_url=recog_src,
                )
                print("[server] Controller ready.")
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"[server] !! FAILED TO START: {e}")
                self.bridge = self.controller = None
                return False, f"Failed to start: {e}"

            STATE.recog_frames = STATE.det_frames = 0
            STATE.events_fired = STATE.item_events = 0
            self.running = True
            # main.py's exact two loops:
            self._item_thread = threading.Thread(
                target=self._run_item, daemon=True)
            self._face_thread = threading.Thread(
                target=self._run_controller, daemon=True)
            self._item_thread.start()
            self._face_thread.start()
            threading.Thread(target=self._watchdog, daemon=True).start()
            print("[server] Item + recognition loops started.")
            return True, "Recognition + billing started."

    def _run_item(self):
        try:
            self.bridge.run_item_detection_loop()
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[server] item loop error: {e}")
        finally:
            STATE.det_online = False

    def _run_controller(self):
        try:
            self.controller.run()          # blocks until QUIT (we trigger it)
        except KeyboardInterrupt:
            pass
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"[server] controller.run error: {e}")
        finally:
            STATE.recog_online = False

    def _watchdog(self):
        """Every 2s, print whether frames/events are actually flowing."""
        import time as _t
        last_r = last_d = 0
        while self.running and not _PIPELINE_STOP.is_set():
            _t.sleep(2.0)
            r, d = STATE.recog_frames, STATE.det_frames
            sess = self.active_session()
            who = sess.customer_name if sess else "none"
            fa = self._face_thread.is_alive() if self._face_thread else False
            ia = self._item_thread.is_alive() if self._item_thread else False
            print(f"[watch] recogFrames+{r-last_r} detFrames+{d-last_d} "
                  f"| faceLoop={'up' if fa else 'DOWN'} itemLoop={'up' if ia else 'DOWN'} "
                  f"| events={STATE.events_fired} itemEvents={STATE.item_events} "
                  f"| session={who}")
            last_r, last_d = r, d

    def stop(self):
        with self.lock:
            if not self.running:
                return False
            self.running = False
            _PIPELINE_STOP.set()           # patched waitKey now returns 'q'
            try:
                if self.bridge:
                    self.bridge.stop()      # also stops the item loop's while
            except Exception:
                pass

        for t in (self._face_thread, self._item_thread):
            if t and t.is_alive():
                t.join(timeout=6)

        try:
            if self.controller and self.controller.engine:
                self.controller.engine.release()
        except Exception:
            pass

        self.controller = self.bridge = None
        STATE.recog_online = STATE.det_online = False
        STATE.recog_jpeg = STATE.det_jpeg = None

        if STATE.recognition_cam or STATE.detection_cam:
            PREVIEW.start()
        return True

    @property
    def auto_billing(self):
        return bool(self.running and STATE.det_online)

    # ── on_event: record for the UI, then run the real billing glue ──
    def _on_event(self, event):
        etype = event.get("event")
        STATE.events_fired += 1
        if etype in ("CUSTOMER_IDENTIFIED", "CUSTOMER_LEFT", "MULTIPLE_FACES"):
            cid  = event.get("customer_id")
            name = event.get("name")
            ui_event = etype
            if etype == "CUSTOMER_IDENTIFIED" and cid and str(cid).startswith("UNK-"):
                ui_event = "UNKNOWN_CONFIRMED"
            with STATE.lock:
                _push(STATE.recognition_log, {
                    "timestamp": _now(), "event": ui_event, "name": name,
                    "customer_id": cid, "confidence": event.get("confidence"),
                })

        # Snapshot the session as a transaction BEFORE the bridge closes it.
        if etype == "CUSTOMER_LEFT" and self.bridge is not None:
            sess = self.bridge._active_session
            if sess is not None:
                try:
                    summary = sess.get_session_summary()
                    items = {}
                    for rec in summary.get("billed_items", []):
                        items[rec["item"]] = items.get(rec["item"], 0) + (
                            1 if rec["direction"] == "taken" else -1)
                    with STATE.lock:
                        _push(STATE.transactions, {
                            "customer_name": summary["customer_name"],
                            "customer_id": summary["staff_id"],
                            "items": {k: v for k, v in items.items() if v > 0},
                            "total": summary["total"],
                            "session_duration": None,
                            "timestamp": _now(),
                        })
                except Exception as e:
                    print(f"[server] transaction snapshot error: {e}")

        try:
            self.bridge.handle_m2_event(event)
        except Exception as e:
            print(f"[server] bridge.handle_m2_event error: {e}")

    def active_session(self):
        if self.bridge is None:
            return None
        return self.bridge._active_session


def _probe_tripwire_x(src):
    """Open the shelf source briefly to learn its width; return centre x."""
    cap = None
    try:
        cap = cv2.VideoCapture(src)
        ok, frame = (cap.read() if cap.isOpened() else (False, None))
        if ok and frame is not None:
            w = frame.shape[1]
            x = int(w * TRIPWIRE_FRACTION)
            print(f"[server] Tripwire x={x} (shelf frame width {w})")
            return x
    except Exception:
        pass
    finally:
        if cap is not None:
            cap.release()
    return None


def _encode(frame):
    try:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            return None
        return base64.b64encode(buf).decode("ascii")
    except Exception:
        return None


PIPELINE = Pipeline()
_install_cv2_redirect()


# ════════════════════════════════════════════════════════════════
#  PREVIEW  (lightweight live feed while NOT recognizing)
# ════════════════════════════════════════════════════════════════
class PreviewStreamer:
    """
    Streams the raw camera feed to the dashboard WITHOUT loading any
    face/item models. This is what makes the camera show up the moment
    you save a URL. It owns the (single) DroidCam connection while
    idle, and releases it the instant recognition starts so the heavy
    pipeline can take over.
    """
    def __init__(self):
        self._threads = []
        self._stop = threading.Event()
        self.running = False

    def start(self):
        self.stop()
        self._stop = threading.Event()
        self.running = True
        recog_src = _resolve_cam(STATE.recognition_cam, 0)
        det_src   = _resolve_cam(STATE.detection_cam, 0)
        print(f"[server] Preview ON — face={recog_src!r} shelf={det_src!r}")
        self._threads = [
            threading.Thread(target=self._stream, args=(recog_src, "recog"), daemon=True),
            threading.Thread(target=self._stream, args=(det_src, "det"), daemon=True),
        ]
        for t in self._threads:
            t.start()

    def _stream(self, src, which):
        cam = CameraStream(stream_url=src)
        if not cam.connect():
            if which == "recog":
                STATE.recog_online = False
            else:
                STATE.det_online = False
            return
        while not self._stop.is_set():
            frame = cam.read_frame()
            if frame is None:
                time.sleep(0.05)
                continue
            if which == "det":
                # Draw the tripwire guide so you can aim items at it even
                # before starting recognition (same position as billing).
                hh, ww = frame.shape[:2]
                lx = int(ww * TRIPWIRE_FRACTION)
                cv2.line(frame, (lx, 0), (lx, hh), (0, 255, 255), 2)
                cv2.putText(frame, "TRIPWIRE", (lx + 6, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            jpg = _encode(frame)
            if which == "recog":
                STATE.recog_jpeg = jpg
                STATE.recog_online = True
            else:
                STATE.det_jpeg = jpg
                STATE.det_online = True
            time.sleep(0.04)
        cam.release()
        if which == "recog":
            STATE.recog_online = False
        else:
            STATE.det_online = False

    def stop(self):
        if not self.running and not self._threads:
            return
        self._stop.set()
        for t in self._threads:
            if t.is_alive():
                t.join(timeout=3)
        self._threads = []
        self.running = False
        time.sleep(0.3)   # let the DroidCam connection fully release


PREVIEW = PreviewStreamer()


# ════════════════════════════════════════════════════════════════
#  ENROLLMENT  (runs your real guided pipeline on a thread)
# ════════════════════════════════════════════════════════════════
def _enroll_set(**kw):
    STATE.enrollment.update(kw)


def _web_guided_capture(camera, name):
    """
    Browser version of enrollment Phase 2. Identical capture/pose logic
    to enr._run_phase2_guided_capture, but instead of cv2.imshow it
    streams the annotated guide frame to the dashboard (STATE.recog_jpeg)
    and pushes the current pose/progress to STATE.enrollment.
    Returns raw_buffer (list of (ts, frame)) or None if cancelled/lost.
    """
    import numpy as _np  # noqa
    H, W          = 480, 640
    failed        = 0
    raw_buffer    = []
    pose_log      = []
    session_start = time.time()
    poses         = enr.HEAD_POSITIONS
    need          = enr.MIN_POSE_FRAMES_REQUIRED

    for idx, (pose_tag, pose_label) in enumerate(poses):
        stage_start    = time.time()
        stage_deadline = stage_start + enr.SECONDS_PER_POSE + enr.POSE_EXTEND_MAX_SEC
        confirmed      = 0
        stage_passed   = False

        print(f"  [{pose_tag.upper():8s}] need {need} confirmed frames")
        _enroll_set(step="capturing",
                    message=pose_label,
                    pose=pose_tag, pose_index=idx + 1, pose_total=len(poses),
                    progress=int(10 + 55 * idx / len(poses)))

        while time.time() < stage_deadline:
            if STATE.enrollment.get("cancel"):
                print("  Enrollment cancelled by user.")
                return None
            raw = camera.read_frame()
            if raw is None:
                failed += 1
                if failed >= enr.MAX_FAILED_READ:
                    print("  Stream lost.")
                    return None
                time.sleep(0.02)
                continue
            failed = 0

            ts    = time.time() - session_start
            frame = cv2.resize(raw, (W, H))
            raw_buffer.append((ts, frame.copy()))

            faces         = enr._detect_faces_mp(frame)
            detected_pose = "unknown"
            if len(faces) == 1:
                _, lm         = faces[0]
                detected_pose = enr._estimate_pose_tag(lm)
                if detected_pose == pose_tag:
                    confirmed += 1
                    pose_log.append((ts, detected_pose))
            if confirmed >= need:
                stage_passed = True

            # ── draw the same overlay the desktop version shows ──
            disp = enr._preprocess(frame).copy()
            CG, CY, CO, CW, CC = (enr.COL_GREEN, enr.COL_YELLOW, enr.COL_ORANGE,
                                  enr.COL_WHITE, enr.COL_CYAN)
            overlay = disp.copy()
            cv2.rectangle(overlay, (0, 0), (W, 70), enr.COL_BLACK, -1)
            cv2.addWeighted(overlay, 0.82, disp, 0.18, 0, disp)
            cv2.putText(disp, "SMART INVENTORY - Guided Capture", (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, CC, 1)
            cv2.putText(disp, f"Enrolling: {name}", (10, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.46, CW, 1)
            cv2.putText(disp, pose_label, (W // 2 - len(pose_label) * 8, H // 2 - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, CG if stage_passed else CY, 2)
            mcol = CG if detected_pose == pose_tag else CO
            cv2.putText(disp, f"Detected: {detected_pose}   Confirmed: {confirmed}/{need}",
                        (10, H // 2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, mcol, 1)
            bx1, by1, bx2, by2 = W // 4, H // 2 + 38, 3 * W // 4, H // 2 + 52
            cv2.rectangle(disp, (bx1, by1), (bx2, by2), (40, 40, 40), -1)
            fill_w = int((bx2 - bx1) * min(confirmed / need, 1.0))
            if fill_w > 0:
                cv2.rectangle(disp, (bx1, by1), (bx1 + fill_w, by2),
                              CG if stage_passed else CY, -1)
            if stage_passed:
                cv2.putText(disp, "POSE CONFIRMED - moving on...", (W // 2 - 130, H // 2 + 72),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, CG, 2)
            else:
                hints = {"left": "Turn head LEFT", "right": "Turn head RIGHT",
                         "up": "Tilt chin UP slightly", "down": "Tilt chin DOWN slightly"}
                h = hints.get(pose_tag, "")
                if h:
                    cv2.putText(disp, h, (W // 2 - len(h) * 4, H // 2 + 72),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.40, CO, 1)
            for i, (ptag, plabel) in enumerate(poses):
                sx  = 10 + i * (W // len(poses))
                col = (CG if i < idx else CY if i == idx else enr.COL_GRAY)
                cv2.putText(disp, ("OK " if i < idx else "") + plabel[:7], (sx, H - 38),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.28, col, 1)
            total_max = (enr.SECONDS_PER_POSE + enr.POSE_EXTEND_MAX_SEC) * len(poses)
            pct = min((time.time() - session_start) / total_max, 1.0)
            cv2.rectangle(disp, (12, H - 20), (W - 12, H - 8), (35, 35, 35), -1)
            fw = int((W - 24) * pct)
            if fw > 0:
                cv2.rectangle(disp, (12, H - 20), (12 + fw, H - 8), CG, -1)
            cv2.putText(disp, f"Pose {idx + 1}/{len(poses)}  -  {len(raw_buffer)} frames",
                        (12, H - 23), cv2.FONT_HERSHEY_SIMPLEX, 0.34, enr.COL_GRAY, 1)
            if len(faces) == 1:
                (fx, fy, fw2, fh), _ = faces[0]
                cv2.rectangle(disp, (fx, fy), (fx + fw2, fy + fh),
                              CG if detected_pose == pose_tag else CO, 2)
            elif len(faces) > 1:
                cv2.putText(disp, "One person only", (W // 2 - 70, H // 2 + 90),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52, enr.COL_RED, 2)

            # stream to the browser instead of cv2.imshow
            STATE.recog_jpeg = _encode(disp)
            STATE.recog_online = True

            if stage_passed:
                break
            time.sleep(0.01)

        print(f"  [{pose_tag.upper():8s}] {confirmed} confirmed")

    print(f"  Capture complete — {len(raw_buffer)} raw frames")
    return raw_buffer


def _enroll_worker(name, stream_url):
    """
    Full in-browser enrollment: guided capture streams to the dashboard,
    then reuses the original Phase 3/4 + embedding + save pipeline.
    No OpenCV window — everything shows in the web UI.
    """
    STATE.enrollment.update({
        "running": True, "cancel": False, "step": "starting", "error": None,
        "result": None, "progress": 5, "message": "Starting camera…",
        "pose": None, "pose_index": 0, "pose_total": len(enr.HEAD_POSITIONS),
    })

    # Open the camera ourselves (non-interactive — no terminal prompts).
    camera = CameraStream(stream_url=stream_url)
    if not camera.connect():
        _enroll_set(running=False, step="error", progress=0,
                    error="Could not open the face camera. Check the DroidCam "
                          "URL/IP and that the phone feed loads in a browser.")
        _resume_preview_after_enroll()
        return

    try:
        raw_buffer = _web_guided_capture(camera, name)
    except Exception as e:
        import traceback; traceback.print_exc()
        _enroll_set(running=False, step="error", progress=0, error=str(e))
        camera.release()
        _resume_preview_after_enroll()
        return
    camera.release()

    if STATE.enrollment.get("cancel"):
        _enroll_set(running=False, step="error", progress=0,
                    error="Enrollment cancelled.")
        _resume_preview_after_enroll()
        return
    if not raw_buffer:
        _enroll_set(running=False, step="error", progress=0,
                    error="Capture failed — camera lost or no frames. Try again "
                          "with better lighting and the face centred.")
        _resume_preview_after_enroll()
        return

    # ── Reuse the original post-capture pipeline (no cv2 windows) ──
    try:
        _enroll_set(step="processing", message="Scoring captured frames…", progress=70)
        extracted  = enr._extract_frames(raw_buffer)
        candidates = enr._run_phase3_quality_scoring(extracted) if extracted else []
        if not candidates:
            _enroll_set(running=False, step="error", progress=0,
                        error="No usable frames — try better lighting and move closer.")
            _resume_preview_after_enroll()
            return

        _enroll_set(message="Selecting best frames…", progress=80)
        final = enr._run_phase4_dedup_and_selection(candidates)
        if not final:
            _enroll_set(running=False, step="error", progress=0,
                        error="No frames selected after dedup — try again.")
            _resume_preview_after_enroll()
            return

        staff_id       = generate_staff_id()
        folder_path, _ = enr.create_customer_folder(name)
        enr._save_frames_to_disk(final, folder_path)

        _enroll_set(message="Generating face embeddings…", progress=88)
        embeddings = enr._generate_arcface_embeddings(final)
        if not embeddings:
            _enroll_set(running=False, step="error", progress=0,
                        error="Could not generate embeddings — enrollment failed.")
            _resume_preview_after_enroll()
            return

        # Duplicate check (non-interactive: flag it, but still save).
        possible_dup = False
        try:
            is_dup, dup_name, dup_id, sim = enr._check_duplicate_multi(embeddings)
            possible_dup = bool(is_dup)
            if is_dup:
                print(f"  [enroll] Possible duplicate of {dup_name} ({dup_id}) sim={sim:.2f}")
        except Exception:
            pass

        _enroll_set(message="Saving to database…", progress=95)
        ok = enr.save_customer_multi_embedding(
            name=name, staff_id=staff_id,
            folder_path=folder_path, embeddings=embeddings,
        )
        if not ok:
            _enroll_set(running=False, step="error", progress=0,
                        error="Database save failed.")
            _resume_preview_after_enroll()
            return
        enr.add_embedding_to_memory(staff_id, name, embeddings)

        result = {
            "name": name, "staff_id": staff_id, "embeddings": len(embeddings),
            "enrolled_at": datetime.datetime.now().strftime("%d/%m/%Y"),
            "possible_dup": possible_dup,
            "poses": ", ".join(c["pose"] for c in final),
        }
        print(f"  [enroll] {name} enrolled as {staff_id} ({len(embeddings)} embeddings)")
        _enroll_set(running=False, step="done", progress=100, result=result,
                    message="Enrollment complete.")
    except Exception as e:
        import traceback; traceback.print_exc()
        _enroll_set(running=False, step="error", progress=0, error=str(e))

    _resume_preview_after_enroll()


def _resume_preview_after_enroll():
    """After enrollment releases the camera, bring the live preview back."""
    time.sleep(0.5)   # let enrollment fully release the DroidCam connection
    if not PIPELINE.running and (STATE.recognition_cam or STATE.detection_cam):
        PREVIEW.start()


# ════════════════════════════════════════════════════════════════
#  ROUTES — page
# ════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return send_from_directory(HERE, "index.html")


# ── customers ────────────────────────────────────────────────────
def _customer_view(c):
    sid = c["staff_id"]
    return {
        "name": c["name"],
        "staff_id": sid,
        "enrolled_at": c.get("enrolled_at"),
        "total_purchases": c.get("total_purchases") or 0,
        "total_spent": c.get("total_spent") or 0,
        "is_unknown": str(sid).startswith("UNK-"),
        "has_embedding": c.get("embedding") is not None,
    }


@app.route("/api/customers")
def api_customers():
    return jsonify([_customer_view(c) for c in get_all_customers()])


@app.route("/api/customers/<staff_id>", methods=["DELETE"])
def api_delete_customer(staff_id):
    if not customer_exists(staff_id):
        return jsonify({"ok": False, "error": "Not found"}), 404
    ok = delete_customer(staff_id)
    if ok:
        try:
            remove_embedding_from_memory(staff_id)
        except Exception:
            pass
    return jsonify({"ok": bool(ok)})


@app.route("/api/customers/<staff_id>/rename", methods=["POST"])
def api_rename_customer(staff_id):
    data = request.get_json(silent=True) or {}
    name   = (data.get("name") or "").strip()
    new_id = (data.get("new_id") or "").strip() or staff_id
    if not name:
        return jsonify({"ok": False, "error": "Name required"}), 400
    ok = rename_unknown_customer(staff_id, name, new_id)
    return jsonify({"ok": bool(ok)})


# ── stats / sessions / logs ──────────────────────────────────────
@app.route("/api/stats")
def api_stats():
    customers = get_all_customers()
    enrolled = sum(1 for c in customers if not str(c["staff_id"]).startswith("UNK-"))
    unknown  = sum(1 for c in customers if str(c["staff_id"]).startswith("UNK-"))
    sess     = _build_sessions()
    today    = datetime.date.today().isoformat()
    with STATE.lock:
        tx_today = [t for t in STATE.transactions]   # in-memory = this run
        revenue  = sum(t.get("total") or 0 for t in tx_today)
    return jsonify({
        "enrolled_customers": enrolled,
        "unknown_captures": unknown,
        "active_sessions": len(sess),
        "transactions_today": len(tx_today),
        "revenue_today": revenue,
        "cameras": {
            "recognition": STATE.recog_online,
            "detection": STATE.det_online,
        },
    })


def _build_sessions():
    """Current active session (the system bills one customer at a time)."""
    sess = PIPELINE.active_session()
    if sess is None:
        return []
    cart = {}
    try:
        bill = PIPELINE.bridge.item_engine.get_session_bill()
        for label, v in bill.get("items", {}).items():
            cart[label] = {"price": v.get("unit_price", 0), "qty": v.get("qty", 0)}
    except Exception:
        pass
    return [{
        "name": sess.customer_name,
        "staff_id": sess.staff_id,
        "start_time": sess.start_time.split(" ")[-1] if " " in sess.start_time else sess.start_time,
        "is_unknown": str(sess.staff_id).startswith("UNK-"),
        "total": sess.running_total,
        "cart": cart,
    }]


@app.route("/api/sessions")
def api_sessions():
    return jsonify(_build_sessions())


@app.route("/api/recognition/log")
def api_rec_log():
    with STATE.lock:
        return jsonify(list(STATE.recognition_log))


@app.route("/api/transactions")
def api_transactions():
    with STATE.lock:
        return jsonify(list(reversed(STATE.transactions)))


@app.route("/api/items/detected")
def api_items_detected():
    with STATE.lock:
        return jsonify(list(STATE.detected_items))


# ── camera frames + status ───────────────────────────────────────
@app.route("/api/camera/recognition/frame")
def api_recog_frame():
    return jsonify({"frame": STATE.recog_jpeg, "online": STATE.recog_online})


@app.route("/api/camera/detection/frame")
def api_det_frame():
    return jsonify({"frame": STATE.det_jpeg, "online": STATE.det_online})


@app.route("/api/camera/status")
def api_cam_status():
    return jsonify({
        "recognition": {"online": STATE.recog_online},
        "detection":   {"online": STATE.det_online},
    })


@app.route("/api/config/cameras", methods=["POST"])
def api_config_cameras():
    """
    Update camera sources. This is how you handle the DroidCam IP
    changing: paste the new URL and save. If recognition is running,
    it is restarted so the new source takes effect immediately. If it
    is idle, we do a quick one-shot reachability check so the Cameras
    page can show Online/Offline right away.
    """
    data = request.get_json(silent=True) or {}
    changed = False
    if "recognition" in data:
        STATE.recognition_cam = data.get("recognition") or ""
        changed = True
    if "detection" in data:
        STATE.detection_cam = data.get("detection") or ""
        changed = True

    if changed and PIPELINE.running:
        PIPELINE.stop()
        ok, msg = PIPELINE.start()
        return jsonify({"ok": ok, "message": msg})

    # Idle: start (or restart) the live preview so the dashboard shows
    # the camera immediately and keeps showing it.
    if STATE.recognition_cam or STATE.detection_cam:
        PREVIEW.start()
    else:
        PREVIEW.stop()
    return jsonify({"ok": True})


# ── pipeline control ─────────────────────────────────────────────
@app.route("/api/pipeline/start", methods=["POST"])
def api_pipeline_start():
    ok, msg = PIPELINE.start()
    return jsonify({"ok": ok, "message": msg}), (200 if ok else 409)


@app.route("/api/pipeline/stop", methods=["POST"])
def api_pipeline_stop():
    PIPELINE.stop()
    return jsonify({"ok": True})


@app.route("/api/pipeline/status")
def api_pipeline_status():
    return jsonify({
        "running": PIPELINE.running,
        "auto_billing": PIPELINE.auto_billing,
    })


# ── manual billing (test path when there is no shelf camera) ─────
@app.route("/api/items/manual-bill", methods=["POST"])
def api_manual_bill():
    data = request.get_json(silent=True) or {}
    item = (data.get("item") or "").strip()
    direction = (data.get("direction") or "taken").strip()
    if not item:
        return jsonify({"ok": False, "error": "No item"}), 400

    sess = PIPELINE.active_session()
    if sess is None:
        return jsonify({"ok": False,
                        "error": "No active customer session to bill."}), 409

    unit = get_price(item)
    signed = unit if direction == "taken" else -unit
    event = {"track_id": 0, "label": item, "direction": direction, "price": signed}
    try:
        record = sess.process_event(event)
        log_item_event(record)
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

    with STATE.lock:
        _push(STATE.detected_items, {
            "time": _now(), "item": item, "direction": direction,
            "customer_id": sess.staff_id, "price": abs(signed), "track_id": 0,
        })
    return jsonify({"ok": True, "running_total": sess.running_total})


# ── enrollment ───────────────────────────────────────────────────
@app.route("/api/enrollment/next-id")
def api_next_id():
    try:
        return jsonify({"staff_id": generate_staff_id()})
    except Exception:
        return jsonify({"staff_id": ""})


@app.route("/api/enrollment/start", methods=["POST"])
def api_enroll_start():
    if PIPELINE.running:
        return jsonify({"ok": False,
                        "error": "Stop recognition before enrolling — "
                                 "both use the face camera."}), 409
    if STATE.enrollment["running"]:
        return jsonify({"ok": False, "error": "An enrollment is already running."}), 409

    data = request.get_json(silent=True) or {}
    name = (data.get("name") or "").strip()
    if not name:
        return jsonify({"ok": False, "error": "Name is required."}), 400

    stream_url = _resolve_cam(STATE.recognition_cam, 0)

    # Release the live preview so enrollment can open the single
    # DroidCam connection (only one client allowed at a time).
    PREVIEW.stop()
    STATE.recog_jpeg = STATE.det_jpeg = None

    threading.Thread(target=_enroll_worker, args=(name, stream_url), daemon=True).start()
    return jsonify({"ok": True})


@app.route("/api/config/recognition", methods=["GET", "POST"])
def api_config_recognition():
    if request.method == "POST":
        data = request.get_json(silent=True) or {}
        thr, flr = _apply_recognition_tuning(
            data.get("threshold"), data.get("floor"))
        print(f"[server] Recognition tuned: threshold={thr} floor={flr}")
        return jsonify({"ok": True, "threshold": thr, "floor": flr})
    return jsonify({"threshold": face_engine.RECOGNITION_THRESHOLD,
                    "floor": face_engine.VOTE_CONFIDENCE_FLOOR})


@app.route("/api/enrollment/status")
def api_enroll_status():
    return jsonify(STATE.enrollment)


@app.route("/api/enrollment/cancel", methods=["POST"])
def api_enroll_cancel():
    if STATE.enrollment.get("running"):
        STATE.enrollment["cancel"] = True
        return jsonify({"ok": True})
    return jsonify({"ok": False, "error": "No enrollment running."})


# ── system info ──────────────────────────────────────────────────
@app.route("/api/system/info")
def api_system_info():
    recog = STATE.recognition_cam or "Laptop webcam (0)"
    det   = STATE.detection_cam or "Laptop webcam (1)"
    return jsonify({
        "recognition_cam": recog,
        "detection_cam": det,
        "face_detection": "MediaPipe + YOLOv8 person ROI",
        "face_recognition": "DeepFace · ArcFace (centroid + vote)",
        "object_detection": "YOLOv8 (best.pt) + ByteTrack tripwire",
        "enrollment_poses": ["Center", "Left", "Right", "Up", "Down"],
        "embeddings_per_customer": 5,
        "recognition_threshold": face_engine.RECOGNITION_THRESHOLD,
        "vote_confidence_floor": face_engine.VOTE_CONFIDENCE_FLOOR,
        "duplicate_threshold": 0.60,
        "session_grace_period_sec": 3,
        "id_format_known": "SI-001",
        "id_format_unknown": "UNK-xxxx",
        "database": "SQLite (inventory.db)",
        "currency": "₦ (Naira)",
        "price_catalog": dict(PRICES),
    })


# ════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    print("=" * 60)
    print("   SMART INVENTORY SYSTEM — Web Server")
    print("=" * 60)
    try:
        startup()          # loads embeddings / DB exactly like main.py
    except Exception as e:
        print(f"[server] startup() warning: {e}")
    print("\nDashboard:  http://localhost:5000")
    print("Set your DroidCam URLs on the Cameras page, then press")
    print("'Start Recognition'.  Ctrl+C here to stop the server.\n")
    # threaded=True so frame polling + control calls don't block each other.
    app.run(host="0.0.0.0", port=5000, threaded=True, debug=False)