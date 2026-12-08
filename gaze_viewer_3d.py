"""3D viewer for the values logged to live_gaze_vectors.txt.

Reads the exact line written by coord_convert.log_live_gaze_vectors and draws, in the
base-camera frame (OpenCV: x right, y down, z forward, mm):
  - the base camera at the origin (frustum mesh + axes)
  - the head (ArUco / eye-midpoint position) as a sphere mesh, plus both eye origins
  - one gaze ray per eye, starting at that eye's origin

Usage:
  python gaze_viewer_3d.py                      # watch live_gaze_vectors.txt
  python gaze_viewer_3d.py --demo               # write synthetic data to a demo file and watch it
  python gaze_viewer_3d.py --demo --snapshot out.png   # render one frame to a PNG, no window

Mouse: drag to orbit, wheel / +,- to zoom. q or Esc to quit.
"""

import argparse
import math
import re
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from coord_convert import log_live_gaze_vectors

HERE = Path(__file__).resolve().parent
DEFAULT_LOG = HERE / "live_gaze_vectors.txt"
RAY_LENGTH_MM = 1000.0
W, H = 1400, 900
TICK_MM = 500  # axis tick and label spacing
SHIFT = 4  # sub-pixel bits for crisp anti-aliased lines

FIELD_RE = re.compile(r"(\w+)=\[([^\]]*)\]")


# Parses one log line back into numpy vectors (None when the log holds None/nan) - function

def read_log(path):
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return None
    line = next((l for l in text.splitlines() if l and not l.startswith("#")), None)
    if line is None:
        return None
    out = {}
    for name, body in FIELD_RE.findall(line):
        try:
            vec = np.array([float(v) for v in body.split(",")], dtype=float)
        except ValueError:
            vec = None
        out[name] = vec if vec is not None and np.all(np.isfinite(vec)) else None
    return out


# Mesh builders. Each returns (vertices Nx3, edges list of index pairs) - functions

def frustum_mesh(size=120.0, depth=160.0):
    h = size / 2.0
    v = np.array([[0, 0, 0], [-h, -h * 0.75, depth], [h, -h * 0.75, depth],
                  [h, h * 0.75, depth], [-h, h * 0.75, depth]], dtype=float)
    return v, [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]


def sphere_mesh(center, radius, rings=6, segments=12):
    verts, edges = [], []
    for i in range(rings + 1):
        phi = math.pi * i / rings
        for j in range(segments):
            theta = 2 * math.pi * j / segments
            verts.append([center[0] + radius * math.sin(phi) * math.cos(theta),
                          center[1] + radius * math.cos(phi),
                          center[2] + radius * math.sin(phi) * math.sin(theta)])
    for i in range(rings + 1):
        for j in range(segments):
            a = i * segments + j
            edges.append((a, i * segments + (j + 1) % segments))
            if i < rings:
                edges.append((a, (i + 1) * segments + j))
    return np.array(verts, dtype=float), edges


def grid_mesh(extent=1500.0, step=250.0, y=600.0):
    verts, edges = [], []
    n = int(extent // step)
    for k in range(-n, n + 1):
        d = k * step
        base = len(verts)
        verts += [[-extent, y, d + extent], [extent, y, d + extent],
                  [d, y, 0.0], [d, y, 2 * extent]]
        edges += [(base, base + 1), (base + 2, base + 3)]
    return np.array(verts, dtype=float), edges


class Viewer:
    def __init__(self):
        self.yaw, self.pitch, self.dist = math.radians(-35), math.radians(22), 2600.0
        self.target = np.array([0.0, 0.0, 900.0])
        self.drag = None
        self.focal = 1150.0
        self.up = np.array([0.0, -1.0, 0.0])  # world 'up' for the orbit camera (camera frame: -y)
        self.static = None
        self.static_key = None

    def eye_pos(self):
        cp, sp = math.cos(self.pitch), math.sin(self.pitch)
        offset = np.array([math.sin(self.yaw) * cp, -sp, -math.cos(self.yaw) * cp]) * self.dist
        return self.target + offset

    # Projects world points into the orbit camera; returns pixel coords and view depth - function

    def project(self, pts):
        eye = self.eye_pos()
        fwd = self.target - eye
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, self.up)
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        rot = np.stack([right, down, fwd])
        cam = (rot @ (np.asarray(pts, dtype=float) - eye).T).T
        k = np.array([[self.focal, 0, W / 2], [0, self.focal, H / 2], [0, 0, 1]], dtype=float)
        px = cv2.projectPoints(cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), k, None)[0].reshape(-1, 2)
        return px, cam[:, 2]

    @staticmethod
    def _fixed(p):
        scale = 1 << SHIFT
        return int(round(p[0] * scale)), int(round(p[1] * scale))

    def line(self, img, a, b, color, thickness=1):
        px, z = self.project(np.array([a, b]))
        if z[0] > 1 and z[1] > 1:
            cv2.line(img, self._fixed(px[0]), self._fixed(px[1]),
                     color, thickness, cv2.LINE_AA, SHIFT)

    def mesh(self, img, verts, edges, color, thickness=1):
        px, z = self.project(verts)
        fixed = [self._fixed(p) for p in px]
        for a, b in edges:
            if z[a] > 1 and z[b] > 1:
                cv2.line(img, fixed[a], fixed[b], color, thickness, cv2.LINE_AA, SHIFT)

    def label(self, img, point, text, color):
        px, z = self.project(np.array([point]))
        if z[0] > 1:
            cv2.putText(img, text, (int(px[0, 0]) + 8, int(px[0, 1]) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    # Draws labeled axes: ticks every TICK_MM, a label on every tick, names at the ends - function

    def axes(self, img):
        specs = (  # (name, direction, min mm, max mm, color BGR, tick direction)
            ("X", np.array([1.0, 0, 0]), -1000, 1000, (110, 110, 255), np.array([0, 0, 1.0])),
            ("Y", np.array([0, 1.0, 0]), -500, 500, (110, 255, 110), np.array([1.0, 0, 0])),
            ("Z", np.array([0, 0, 1.0]), 0, 2000, (255, 170, 100), np.array([1.0, 0, 0])),
        )
        for name, direction, lo, hi, color, tick_dir in specs:
            self.line(img, direction * lo, direction * hi, color, 1)
            dim = tuple(int(c * 0.75) for c in color)
            for mm in range(lo, hi + 1, TICK_MM):
                if mm == 0:
                    continue
                point = direction * mm
                self.line(img, point - tick_dir * 18, point + tick_dir * 18, color, 1)
                px, z = self.project(np.array([point]))
                if z[0] > 1:
                    cv2.putText(img, str(mm), (int(px[0, 0]) + 6, int(px[0, 1]) + 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, dim, 1, cv2.LINE_AA)
            px, z = self.project(np.array([direction * (hi + 60)]))
            if z[0] > 1:
                cv2.putText(img, f"{name} (mm)", (int(px[0, 0]) - 55, int(px[0, 1]) + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

    def on_mouse(self, event, x, y, flags, _):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drag = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self.drag = None
        elif event == cv2.EVENT_MOUSEMOVE and self.drag:
            self.yaw -= (x - self.drag[0]) * 0.008
            self.pitch = float(np.clip(self.pitch + (y - self.drag[1]) * 0.008, -1.4, 1.4))
            self.drag = (x, y)
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.dist *= 0.9 if flags > 0 else 1.1

    # Draws one frame from a parsed log dict - function

    def render(self, data):
        key = (self.yaw, self.pitch, self.dist)
        if key != self.static_key:  # grid, axes and camera only change when the view does
            layer = np.full((H, W, 3), (28, 22, 18), np.uint8)
            self.mesh(layer, *grid_mesh(step=500.0), (58, 52, 46))
            self.axes(layer)
            self.mesh(layer, *frustum_mesh(), (255, 220, 120), 1)
            self.label(layer, (0, 0, 0), "base camera (0,0,0)", (255, 220, 120))
            cv2.putText(layer, "camera frame: x right, y down, z forward (mm)", (14, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 160), 1, cv2.LINE_AA)
            self.static, self.static_key = layer, key
        img = self.static.copy()

        status = "waiting for data..."
        head = data.get("aruco_pos_mm") if data else None
        if head is not None:
            self.mesh(img, *sphere_mesh(head, 50.0), (120, 200, 255), 1)
            self.label(img, head, "head (aruco)", (120, 200, 255))
            status = "head=({:.0f}, {:.0f}, {:.0f}) mm".format(*head)
            for side, color in (("left", (80, 160, 255)), ("right", (120, 255, 140))):
                origin = data.get(f"{side}_origin_cam_mm")
                vec = data.get(f"{side}_vector_cam")
                if origin is None:
                    continue
                cv2.circle(img, self._fixed(self.project(np.array([origin]))[0][0]), 3 << SHIFT, color, -1, cv2.LINE_AA, SHIFT)
                if vec is None:
                    continue
                end = origin + vec * RAY_LENGTH_MM
                self.line(img, origin, end, color, 2)
                px, z = self.project(np.array([end]))
                if z[0] > 1:
                    cv2.circle(img, self._fixed(px[0]), 4 << SHIFT, color, -1, cv2.LINE_AA, SHIFT)
                status += f" | {side}_cam=[{vec[0]:.4f}, {vec[1]:.4f}, {vec[2]:.4f}]"

            # Mean gaze: average of the available unit vectors, starting at the eye midpoint
            vectors = [(side, data.get(f"{side}_vector_cam")) for side in ("left", "right")]
            vectors = [(side, v) for side, v in vectors if v is not None]
            total = sum((v / np.linalg.norm(v) for _, v in vectors), np.zeros(3)) if vectors else None
            if total is not None and np.linalg.norm(total) > 1e-9:
                mean = total / np.linalg.norm(total)
                tip = head + mean * RAY_LENGTH_MM
                self.line(img, head, tip, (255, 255, 255), 3)
                px, z = self.project(np.array([tip]))
                if z[0] > 1:
                    cv2.circle(img, self._fixed(px[0]), 5 << SHIFT, (255, 255, 255), -1, cv2.LINE_AA, SHIFT)
                tag = "mean gaze" if len(vectors) == 2 else f"mean gaze ({vectors[0][0]} eye only)"
                self.label(img, tip, tag, (255, 255, 255))
                status += f" | mean=[{mean[0]:.4f}, {mean[1]:.4f}, {mean[2]:.4f}]"
        cv2.putText(img, status, (14, H - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (220, 220, 220), 1, cv2.LINE_AA)
        return img


# Demo writer: sweeps the head-frame gaze and writes through the real logging function - function

def demo_writer(path, stop):
    t0 = time.time()
    while not stop.is_set():
        t = time.time() - t0
        yaw, pitch = 0.5 * math.sin(t * 0.9), 0.2 * math.sin(t * 1.7)
        direction = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
        # roll=180: the wearer faces the base camera (head x -> camera -z)
        log_live_gaze_vectors(
            path, direction, direction,
            120.0 * math.sin(t * 0.4), -40.0, 1100.0 + 150.0 * math.sin(t * 0.3),
            180.0, 0.0, 0.0, 32.0, 32.0,
        )
        time.sleep(0.03)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=str(DEFAULT_LOG))
    parser.add_argument("--demo", action="store_true", help="write synthetic data to a temp file and watch it")
    parser.add_argument("--snapshot", help="render one frame to this PNG and exit")
    args = parser.parse_args()

    path, stop = args.file, threading.Event()
    if args.demo:
        path = str(Path(tempfile.gettempdir()) / "demo_gaze_vectors.txt")
        threading.Thread(target=demo_writer, args=(path, stop), daemon=True).start()
        time.sleep(0.3)

    viewer = Viewer()
    if args.snapshot:
        cv2.imwrite(args.snapshot, viewer.render(read_log(path)))
        stop.set()
        return

    cv2.namedWindow("gaze 3d")
    cv2.setMouseCallback("gaze 3d", viewer.on_mouse)
    while True:
        cv2.imshow("gaze 3d", viewer.render(read_log(path)))
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
        if key in (ord("+"), ord("=")):
            viewer.dist *= 0.9
        if key == ord("-"):
            viewer.dist *= 1.1
    stop.set()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
