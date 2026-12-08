"""3D wireframe reconstruction of the robot arm (ET_IK_Arm.ino) in the arm frame.

Arm frame (inches), as used by coord_convert and the firmware:
  origin = arm reference point (the base axis at the arm's z = 0 level)
  x points back toward the person, y is the person's left, z is up.

Draws, with thin 1 px anti-aliased lines:
  - the arm as wireframe prisms, in its resting pose (every servo at PWM 285 = 0 deg)
  - the origin, labeled axes in inches, the table plane, and a circle in the xy plane
    whose radius is the arm's full reach (4.0 + 3.5 + 7.0 in)
  - the base camera, tilted 40 deg upward from horizontal, looking toward the person
  - optionally the arm posed at a target (the firmware's IK, ported to Python)

Usage:
  python arm_viewer_3d.py                          # resting pose
  python arm_viewer_3d.py --target 9 3 6           # also pose the arm at x y z (inches)
  python arm_viewer_3d.py --sweep                  # animate IK targets
  python arm_viewer_3d.py --snapshot out.png       # one frame to a PNG, no window

Mouse: drag to orbit, wheel / +,- to zoom. q or Esc to quit.
"""

import argparse
import math
import time

import cv2
import numpy as np

from coord_convert import CAMERA_OFFSET_IN, CAMERA_TILT_DEG, camera_rotation
from gaze_viewer_3d import Viewer, SHIFT, W, H

# Arm geometry and servo limits, copied from ET_IK_Arm_new.ino
BASE_TO_SHOULDER = 0.5
L1, L2, L3 = 4.0, 3.5, 7.0  # shoulder-elbow, elbow-wrist, wrist-tip
CENTER, PWM_PER_DEGREE = 285, 200.0 / 90.0
BASE_LIM, SHOULDER_LIM, ELBOW_LIM, WRIST_LIM = (60, 512), (85, 485), (60, 530), (90, 490)
BASE_DIR, SHOULDER_DIR, ELBOW_DIR, WRIST_DIR = -1, 1, 1, -1
DEFAULT_PITCH, PITCH_STEP = -90.0, 5.0
MAX_REACH = L1 + L2 + L3
REACH_TOLERANCE = 0.01  # inches of slack on the wrist reach check, as in the firmware

TABLE_OFFSET_IN = 2.75  # drawn table surface below the arm origin

# BGR colors
C_UPPER, C_FORE, C_TOOL = (255, 175, 95), (140, 225, 140), (90, 170, 255)
C_GHOST, C_CIRCLE, C_CAM = (105, 98, 90), (90, 150, 235), (255, 220, 120)
C_AXIS = {"x": (110, 110, 255), "y": (110, 255, 110), "z": (255, 170, 100)}
C_TEXT, C_DIM = (225, 225, 225), (150, 150, 150)
TICK_IN = 5


# ---------------------------------------------------------------- firmware IK, ported ----

def wrap_degrees(a):
    while a > 180.0:
        a -= 360.0
    while a < -180.0:
        a += 360.0
    return a


def angle_ok(angle, direction, lim):
    return lim[0] <= CENTER + direction * angle * PWM_PER_DEGREE <= lim[1]


def solve_planar(r, shoulder_z, pitch_deg):
    p = math.radians(pitch_deg)
    wr, wz = r - L3 * math.cos(p), shoulder_z - L3 * math.sin(p)
    reach = math.hypot(wr, wz)
    if reach < abs(L1 - L2) or reach > L1 + L2 + REACH_TOLERANCE:  # ET_IK_Arm_new.ino rejects out-of-reach points
        return None
    cos_e = max(-1.0, min(1.0, (wr * wr + wz * wz - L1 * L1 - L2 * L2) / (2 * L1 * L2)))
    e = math.acos(cos_e)
    s = math.atan2(wz, wr) - math.atan2(L2 * math.sin(e), L1 + L2 * math.cos(e))
    w = p - s - e
    return 90.0 - math.degrees(s), math.degrees(e), wrap_degrees(math.degrees(w))


def solve_arm(x, y, z, preferred=DEFAULT_PITCH):
    """Returns (base, shoulder, elbow, wrist, pitch) in degrees, or None, like moveToPoint."""
    base = math.degrees(math.atan2(y, x))
    if not angle_ok(base, BASE_DIR, BASE_LIM):
        return None
    r, shoulder_z = math.hypot(x, y), z - BASE_TO_SHOULDER
    offset = 0.0
    while offset <= 180.0:
        for side in (0, 1):
            if side == 1 and offset in (0.0, 180.0):
                continue
            pitch = wrap_degrees(preferred + (offset if side == 0 else -offset))
            sol = solve_planar(r, shoulder_z, pitch)
            if sol and angle_ok(sol[0], SHOULDER_DIR, SHOULDER_LIM) \
                    and angle_ok(sol[1], ELBOW_DIR, ELBOW_LIM) \
                    and angle_ok(sol[2], WRIST_DIR, WRIST_LIM):
                return (base, *sol, pitch)
        offset += PITCH_STEP
    return None


def forward_kinematics(base, shoulder, elbow, wrist):
    """Joint positions [origin, shoulder, elbow, wrist, tip] in the arm frame (inches)."""
    t1 = math.radians(90.0 - shoulder)  # shoulder angle from horizontal
    t2 = t1 + math.radians(elbow)
    t3 = t2 + math.radians(wrist)
    rz = [(0.0, 0.0), (0.0, BASE_TO_SHOULDER)]
    for length, ang in ((L1, t1), (L2, t2), (L3, t3)):
        rz.append((rz[-1][0] + length * math.cos(ang), rz[-1][1] + length * math.sin(ang)))
    phi = math.radians(base)
    return np.array([[r * math.cos(phi), r * math.sin(phi), z] for r, z in rz])


# --------------------------------------------------------------------------- meshes ----

def prism_mesh(p0, p1, half=0.16):
    """Thin square prism between two points: 8 vertices, 12 edges."""
    d = p1 - p0
    d = d / np.linalg.norm(d)
    ref = np.array([0.0, 0.0, 1.0]) if abs(d[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
    v = np.cross(d, u)
    ring = [(-1, -1), (1, -1), (1, 1), (-1, 1)]
    verts = [p + half * (a * u + b * v) for p in (p0, p1) for a, b in ring]
    edges = [(i, (i + 1) % 4) for i in range(4)] + [(4 + i, 4 + (i + 1) % 4) for i in range(4)] \
        + [(i, i + 4) for i in range(4)]
    return np.array(verts), edges


def ring_mesh(center, normal, radius, segments=24):
    n = np.asarray(normal, dtype=float)
    n /= np.linalg.norm(n)
    ref = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    u = np.cross(n, ref)
    u /= np.linalg.norm(u)
    v = np.cross(n, u)
    verts = [center + radius * (math.cos(a) * u + math.sin(a) * v)
             for a in np.linspace(0, 2 * math.pi, segments, endpoint=False)]
    return np.array(verts), [(i, (i + 1) % segments) for i in range(segments)]


def camera_mesh(rot, offset, size=1.6, depth=2.2):
    hw, hh = size / 2.0, size * 0.375
    local = np.array([[0, 0, 0], [-hw, -hh, depth], [hw, -hh, depth], [hw, hh, depth], [-hw, hh, depth]])
    edges = [(0, 1), (0, 2), (0, 3), (0, 4), (1, 2), (2, 3), (3, 4), (4, 1)]
    return (rot @ local.T).T + offset, edges


# --------------------------------------------------------------------------- viewer ----

class ArmViewer(Viewer):
    def __init__(self):
        super().__init__()
        self.up = np.array([0.0, 0.0, 1.0])
        self.yaw, self.pitch, self.dist = math.radians(-32), math.radians(16), 36.0
        self.target = np.array([4.0, 0.0, 7.0])
        self.axis_ranges = {"x": (-15, 25), "y": (-15, 15), "z": (0, 20)}

    def eye_pos(self):
        cp = math.cos(self.pitch)
        return self.target + self.dist * np.array(
            [cp * math.cos(self.yaw), cp * math.sin(self.yaw), math.sin(self.pitch)])

    def tag(self, img, point, text, color=C_TEXT, dx=10, dy=4, size=0.45):
        px, z = self.project(np.array([point]))
        if z[0] > 1:
            cv2.circle(img, self._fixed(px[0]), 2 << SHIFT, color, -1, cv2.LINE_AA, SHIFT)
            cv2.putText(img, text, (int(px[0, 0]) + dx, int(px[0, 1]) + dy),
                        cv2.FONT_HERSHEY_SIMPLEX, size, color, 1, cv2.LINE_AA)

    def axes(self, img):
        for name, d, (lo, hi) in (("x", (1, 0, 0), self.axis_ranges["x"]), ("y", (0, 1, 0), self.axis_ranges["y"]),
                                  ("z", (0, 0, 1), self.axis_ranges["z"])):
            d, color = np.array(d, dtype=float), C_AXIS[name]
            dim = tuple(int(c * 0.7) for c in color)
            self.line(img, d * (15 if name == "z" else lo), d * hi, color, 1)
            tick = np.array([0.0, 0.0, 0.5]) if name != "z" else np.array([0.0, 0.5, 0.0])
            for v in range(lo, hi + 1, TICK_IN):
                if v == 0:
                    continue
                self.line(img, d * v - tick, d * v + tick, color, 1)
                self.tag(img, d * v, str(v), dim, 6, 12, 0.38)
            label = {"x": "X toward person (in)", "y": "Y person's left (in)", "z": "Z up (in)"}[name]
            self.tag(img, d * (hi + 1.5), label, color, -4, 4, 0.5)

    def table(self, img):
        z, n = -TABLE_OFFSET_IN, 15
        for k in range(-n, n + 1, 5):
            self.line(img, (-n, k, z), (n, k, z), (60, 55, 50), 1)
            self.line(img, (k, -n, z), (k, n, z), (60, 55, 50), 1)
        self.tag(img, (n, -n, z), f"table  z = -{TABLE_OFFSET_IN} in", C_DIM, 6, 14, 0.4)

    def circle_xy(self, img):
        a = np.linspace(0, 2 * math.pi, 120, endpoint=False)
        verts = np.stack([MAX_REACH * np.cos(a), MAX_REACH * np.sin(a), np.zeros_like(a)], axis=1)
        self.mesh(img, verts, [(i, (i + 1) % len(a)) for i in range(len(a))], C_CIRCLE, 1)
        self.tag(img, (0, -MAX_REACH, 0), f"xy circle  r = {MAX_REACH:g} in  (4.0 + 3.5 + 7.0 full reach)",
                 C_CIRCLE, 8, 4, 0.42)

    def camera(self, img):
        rot = camera_rotation(CAMERA_TILT_DEG)
        verts, edges = camera_mesh(rot, CAMERA_OFFSET_IN)
        self.mesh(img, verts, edges, C_CAM, 1)
        axis = rot[:, 2]
        self.line(img, CAMERA_OFFSET_IN, CAMERA_OFFSET_IN + axis * 10.0, C_CAM, 1)
        self.line(img, CAMERA_OFFSET_IN, CAMERA_OFFSET_IN + np.array([10.0, 0, 0]), C_DIM, 1)
        arc = np.array([CAMERA_OFFSET_IN + 6.0 * np.array([math.cos(math.radians(a)), 0, math.sin(math.radians(a))])
                        for a in np.linspace(0, CAMERA_TILT_DEG, 14)])
        self.mesh(img, arc, [(i, i + 1) for i in range(len(arc) - 1)], C_CAM, 1)
        self.tag(img, CAMERA_OFFSET_IN + 6.4 * np.array([math.cos(math.radians(CAMERA_TILT_DEG / 2)), 0,
                                                       math.sin(math.radians(CAMERA_TILT_DEG / 2))]),
                 f"{CAMERA_TILT_DEG:g} deg", C_CAM, 6, -2, 0.42)
        self.tag(img, CAMERA_OFFSET_IN + axis * 10.0, "base camera optical axis (tilted up, facing person)",
                 C_CAM, 8, -8, 0.42)

    def arm(self, img, joints, colors, base_deg, rings=True):
        # segments: base stub (origin-shoulder), upper arm, forearm, tool (wrist-tip)
        for i, color in enumerate((colors[0], colors[0], colors[1], colors[2])):
            verts, edges = prism_mesh(joints[i], joints[i + 1])
            self.mesh(img, verts, edges, color, 1)
        if rings:
            phi = math.radians(base_deg)
            axis = np.array([-math.sin(phi), math.cos(phi), 0.0])  # servo axes lie perpendicular to the arm plane
            for p in joints[1:4]:
                self.mesh(img, *ring_mesh(p, axis, 0.42), colors[0], 1)
            self.mesh(img, *ring_mesh(joints[0], (0, 0, 1), 1.1), colors[0], 1)

    def base_image(self):
        """Background with table, axes, xy circle and camera; redrawn only when the view changes."""
        key = (self.yaw, self.pitch, self.dist)
        if key != self.static_key:
            layer = np.full((H, W, 3), (28, 22, 18), np.uint8)
            self.table(layer)
            self.axes(layer)
            self.circle_xy(layer)
            self.camera(layer)
            self.static, self.static_key = layer, key
        return self.static.copy()

    def render(self, pose=None, goal=None):
        img = self.base_image()
        rest = forward_kinematics(0, 0, 0, 0)
        if pose is None:
            self.arm(img, rest, (C_UPPER, C_FORE, C_TOOL), 0)
        else:
            self.arm(img, rest, (C_GHOST,) * 3, 0, rings=False)
            self.arm(img, forward_kinematics(*pose[:4]), (C_UPPER, C_FORE, C_TOOL), pose[0])
        self.tag(img, rest[0], "origin (0, 0, 0) = arm reference point", C_TEXT, -310, 34, 0.5)
        self.tag(img, rest[1], "shoulder  servo ch1", C_UPPER, -170, -10)
        self.tag(img, rest[2], "elbow  servo ch2", C_FORE, -150, 4)
        self.tag(img, rest[3], "wrist  servo ch3", C_TOOL, -150, 4)
        self.tag(img, rest[4], "REST pose: all servos at PWM 285 (0 deg), tip (0, 0, 15 in)", C_TOOL, 12, 0, 0.5)

        lines = ["base servo ch0 rotates about the z axis at the origin;  0.5 in base-to-shoulder offset"]
        if goal is not None:
            self.tag(img, goal, f"target ({goal[0]:.1f}, {goal[1]:.1f}, {goal[2]:.1f})", (255, 255, 255), 8, -8, 0.5)
            if pose is None:
                lines.append("target unreachable: the firmware prints 'Target is unreachable.'")
            else:
                tip = forward_kinematics(*pose[:4])[4]
                lines.append("pose  base {:.1f}  shoulder {:.1f}  elbow {:.1f}  wrist {:.1f}  pitch {:.0f} deg   "
                             "tip miss {:.2f} in".format(*pose, np.linalg.norm(tip - goal)))
        lines.append("camera frame is not the arm frame: rotated by the {:g} deg tilt, origin offset {}".format(
            CAMERA_TILT_DEG, np.round(CAMERA_OFFSET_IN, 2).tolist()))
        for i, text in enumerate(lines):
            cv2.putText(img, text, (14, H - 16 - 22 * (len(lines) - 1 - i)), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, C_TEXT, 1, cv2.LINE_AA)
        cv2.putText(img, "arm frame (inches): x toward person, y person's left, z up", (14, 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_DIM, 1, cv2.LINE_AA)
        return img


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=float, nargs=3, metavar=("X", "Y", "Z"), help="pose the arm at this point (in)")
    parser.add_argument("--sweep", action="store_true", help="animate IK targets")
    parser.add_argument("--snapshot", help="render one frame to this PNG and exit")
    args = parser.parse_args()

    viewer = ArmViewer()
    goal = np.array(args.target) if args.target else None
    if args.snapshot:
        cv2.imwrite(args.snapshot, viewer.render(solve_arm(*goal) if goal is not None else None, goal))
        return

    cv2.namedWindow("arm 3d")
    cv2.setMouseCallback("arm 3d", viewer.on_mouse)
    t0, pose = time.time(), None
    while True:
        if args.sweep:
            t = time.time() - t0
            goal = np.array([1.5 + 1.0 * math.sin(0.7 * t), 3.0 * math.sin(0.5 * t), 9.5 + 0.5 * math.cos(0.4 * t)])
        if goal is not None:
            pose = solve_arm(*goal)
        cv2.imshow("arm 3d", viewer.render(pose, goal))
        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):
            break
        if key in (ord("+"), ord("=")):
            viewer.dist *= 0.9
        if key == ord("-"):
            viewer.dist *= 1.1
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
