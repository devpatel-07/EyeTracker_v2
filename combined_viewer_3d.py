"""Combined 3D view: the person's gaze (from live_gaze_vectors.txt) and the robot arm it would drive.

Everything is drawn in the ARM frame, in inches:
  origin = arm reference point, x toward the person, y the person's left, z up.
The gaze log is in the base-camera frame (millimeters). It is converted here:
  position_in = R @ (position_mm / 25.4) + CAMERA_OFFSET_IN        direction = R @ direction
where R is the camera-to-arm basis transform with 40 deg upward tilt (coord_convert.camera_rotation).

Drawn: base camera, arm (rest pose dimmed when posed), the xy circle, head, both eyes, the left, right
and mean gaze rays, the gaze target, and the arm posed by the firmware's IK at that target.

Gaze target: viewing depth cannot be measured reliably, so the person is assumed to be looking at a spot
in the arm-frame z=0 plane (radius CIRCLE_RADIUS_IN = the arm's full reach). The target
is where the mean gaze ray meets that plane. If the arm cannot reach that point, the target is moved along the line
from the arm base to the nearest radius the arm can reach.

Usage:
  python combined_viewer_3d.py                 # watch live_gaze_vectors.txt
  python combined_viewer_3d.py --demo          # synthetic head and gaze, written through the real logger
  python combined_viewer_3d.py --demo --snapshot out.png
  python combined_viewer_3d.py --print-target  # print one firmware-format XYZ triple
"""

import argparse
import math
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

import arm_viewer_3d as arm
from arm_viewer_3d import (ArmViewer, BASE_DIR, BASE_LIM, angle_ok, C_DIM, C_FORE, C_GHOST, C_TEXT, C_TOOL, C_UPPER,
                           forward_kinematics, ring_mesh, solve_arm)
from coord_convert import (
    CAMERA_OFFSET_IN, CAMERA_TILT_DEG, MM_PER_IN, arm_gaze_plane_point,
    camera_direction_to_arm as dir_to_arm, camera_point_to_arm_inches as point_to_arm,
    camera_rotation, format_arm_target_inches, log_live_gaze_vectors,
)
from gaze_viewer_3d import H, SHIFT, W, read_log, sphere_mesh

HERE = Path(__file__).resolve().parent
DEFAULT_LOG = HERE / "live_gaze_vectors.txt"

RAY_LENGTH_IN = 40.0  # drawn length only; gaze is a direction
CIRCLE_RADIUS_IN = arm.MAX_REACH  # the xy circle at z = 0 (4.0 + 3.5 + 7.0 in)

C_LEFT, C_RIGHT, C_MEAN, C_TARGET = (80, 160, 255), (120, 255, 140), (255, 255, 255), (255, 120, 255)
ROT = camera_rotation(CAMERA_TILT_DEG)


# Radii along z = 0 where the arm can put its tip, found once with the firmware's IK. Each radius must have
# reachable neighbors on both sides (a margin of one step) so float rounding on the board cannot flip it - function

REACH_STEP_IN = 0.05
_reach_radii = None


def reachable_radii():
    global _reach_radii
    if _reach_radii is None:
        steps = int(CIRCLE_RADIUS_IN / REACH_STEP_IN) + 1
        ok = [solve_arm(i * REACH_STEP_IN, 0.0, 0.0) is not None for i in range(steps)]
        _reach_radii = np.array([i * REACH_STEP_IN for i in range(1, steps - 1) if ok[i - 1] and ok[i] and ok[i + 1]])
    return _reach_radii


# Where the person is looking: the point where the mean gaze ray meets the z = 0 plane. If the arm cannot reach it,
# the point is moved along the line from the arm base to the nearest radius the arm can reach, which shrinks or grows
# the circle through the point until the arm reaches it - function

def gaze_target(head, mean):
    hit, note = arm_gaze_plane_point(head, mean)
    if hit is None:
        return None, None, note
    radii = reachable_radii()
    if not len(radii):
        return None, hit, "the arm cannot reach any point on the table plane"
    azimuth = math.atan2(hit[1], hit[0])
    if not angle_ok(math.degrees(azimuth), BASE_DIR, BASE_LIM):
        return None, hit, "gaze direction is outside the base rotation range"
    radius = math.hypot(hit[0], hit[1])
    nearest = float(radii[np.argmin(np.abs(radii - radius))])
    if abs(nearest - radius) <= REACH_STEP_IN / 2:
        return hit, hit, f"gaze meets the table {radius:.1f} in from the arm, {note}"
    point = np.array([nearest * math.cos(azimuth), nearest * math.sin(azimuth), 0.0])
    return point, hit, (f"gaze meets the table {radius:.1f} in from the arm, {note}; "
                        f"arm reaches {radii[0]:.1f}-{radii[-1]:.1f} in, so target moved to {nearest:.1f} in")


# Reads the log and returns everything in the arm frame - function

def scene_from_log(data):
    if not data or data.get("aruco_pos_mm") is None:
        return None
    scene = {"head": point_to_arm(data["aruco_pos_mm"]), "eyes": {}, "dirs": {}, "raw": data}
    for side in ("left", "right"):
        origin, vec = data.get(f"{side}_origin_cam_mm"), data.get(f"{side}_vector_cam")
        scene["eyes"][side] = point_to_arm(origin) if origin is not None else None
        scene["dirs"][side] = dir_to_arm(vec) if vec is not None else None
    units = [v for v in scene["dirs"].values() if v is not None]
    total = sum(units, np.zeros(3)) if units else None
    scene["mean"] = total / np.linalg.norm(total) if total is not None and np.linalg.norm(total) > 1e-9 else None
    scene["target"], scene["plane_hit"], scene["mode"] = (None, None, "waiting for gaze vectors") \
        if scene["mean"] is None else gaze_target(scene["head"], scene["mean"])
    scene["pose"] = solve_arm(*scene["target"]) if scene["target"] is not None else None
    return scene


def arm_command_target(snapshot):
    """Return the same reachable target the combined viewer uses to pose the arm."""
    scene = scene_from_log(snapshot)
    if scene is None:
        return None, "no valid ArUco position"
    if scene["target"] is None:
        return None, scene["mode"]
    if scene["pose"] is None:
        return None, "the viewer's arm model cannot reach it"
    return scene["target"], scene["mode"]


class CombinedViewer(ArmViewer):
    def __init__(self):
        super().__init__()
        self.yaw, self.pitch, self.dist = math.radians(-38), math.radians(20), 52.0
        self.target = np.array([9.0, 0.0, 6.0])
        self.axis_ranges = {"x": (-15, 30), "y": (-15, 15), "z": (0, 20)}

    def cross(self, img, p, color, size=1.0):
        for axis in np.eye(3):
            self.line(img, p - axis * size, p + axis * size, color, 1)

    def render(self, data):
        img = self.base_image()
        scene = scene_from_log(data)
        rest = forward_kinematics(0, 0, 0, 0)
        pose = scene["pose"] if scene else None
        colors = (C_UPPER, C_FORE, C_TOOL)
        if pose is None:
            self.arm(img, rest, colors, 0)
            self.tag(img, rest[4], "arm at rest", C_TOOL, 10, 0)
        else:
            self.arm(img, rest, (C_GHOST,) * 3, 0, rings=False)
            joints = forward_kinematics(*pose[:4])
            self.arm(img, joints, colors, pose[0])
            self.tag(img, joints[4], "arm tip", C_TOOL, 12, 18)
        self.tag(img, rest[0], "arm origin (0, 0, 0)", C_TEXT, -170, 22, 0.45)

        lines = ["waiting for gaze data (live_gaze_vectors.txt has no head position yet)..."]
        if scene:
            head, eyes, dirs = scene["head"], scene["eyes"], scene["dirs"]
            # rays stop just past the target so they do not run through the table
            ray_len = float(np.linalg.norm(scene["target"] - head)) + 3.0 if scene["target"] is not None else RAY_LENGTH_IN
            self.mesh(img, *sphere_mesh(head, 2.2), C_TEXT, 1)
            self.tag(img, head, "head (eye midpoint)", C_TEXT, 34, -34, 0.45)
            lines = ["head ({:.1f}, {:.1f}, {:.1f}) in".format(*head)]
            for side, color in (("left", C_LEFT), ("right", C_RIGHT)):
                if eyes[side] is None:
                    continue
                cv2.circle(img, self._fixed(self.project(np.array([eyes[side]]))[0][0]), 3 << SHIFT, color, -1,
                           cv2.LINE_AA, SHIFT)
                if dirs[side] is not None:
                    end = eyes[side] + dirs[side] * ray_len
                    self.line(img, eyes[side], end, color, 1)
                    self.tag(img, eyes[side], f"{side} gaze", color, -70 if side == "left" else 14, -14, 0.42)
                    lines[0] += "   {} [{:.3f}, {:.3f}, {:.3f}]".format(side, *scene["raw"][f"{side}_vector_cam"])
            if scene["mean"] is not None:
                end = head + scene["mean"] * ray_len
                self.line(img, head, end, C_MEAN, 2)
                self.tag(img, head + scene["mean"] * 7.0, "mean gaze", C_MEAN, 10, 18, 0.45)
            hit = scene["plane_hit"]
            if hit is not None and scene["target"] is not None and np.linalg.norm(hit - scene["target"]) > 0.05:
                self.line(img, hit, scene["target"], C_DIM, 1)
                self.cross(img, hit, C_DIM, 0.8)
                self.tag(img, hit, "gaze hit (unreachable)", C_DIM, 10, 16, 0.42)
            if scene["target"] is not None:
                t = scene["target"]
                self.cross(img, t, C_TARGET, 1.2)
                self.tag(img, t, "gaze target ({:.1f}, {:.1f}, {:.1f})".format(*t), C_TARGET, 14, -12, 0.45)
            lines.append("target: " + scene["mode"])
            if pose is not None:
                tip = forward_kinematics(*pose[:4])[4]
                lines.append("arm  base {:.1f}  shoulder {:.1f}  elbow {:.1f}  wrist {:.1f}  pitch {:.0f} deg   "
                             "tip miss {:.2f} in".format(*pose, np.linalg.norm(tip - scene["target"])))
            elif scene["target"] is not None:
                lines.append("target unreachable: the firmware would print 'Target is unreachable.'")
        for i, text in enumerate(lines):
            cv2.putText(img, text, (14, H - 16 - 22 * (len(lines) - 1 - i)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        C_TEXT, 1, cv2.LINE_AA)
        cv2.putText(img, "arm frame (inches): x toward person, y person's left, z up.  gaze log mm -> in, "
                    f"camera tilted {CAMERA_TILT_DEG:g} deg up", (14, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, C_DIM,
                    1, cv2.LINE_AA)
        return img


# Demo writer: the head sways about 21 in from the arm and 12 in above it, and both eyes look at one spot
# that wanders over the circle. Written through the real log_live_gaze_vectors - function

def demo_writer(path, stop):
    t0, ipd_half = time.time(), 35.0
    while not stop.is_set():
        t = time.time() - t0
        head_arm = np.array([21.0 + 3.0 * math.sin(0.3 * t), 2.0 * math.sin(0.2 * t), 12.0 + 0.5 * math.sin(0.5 * t)])
        radius, az = 12.5 + 1.5 * math.sin(0.7 * t), math.radians(25.0 * math.sin(0.5 * t))
        spot = np.array([radius * math.cos(az), radius * math.sin(az), 0.0])
        head_cam_mm = ROT.T @ (head_arm - CAMERA_OFFSET_IN) * MM_PER_IN
        vectors = []
        for sign in (1.0, -1.0):  # roll = 180 marker pose: left eye is +x in the camera frame
            eye_arm = point_to_arm(head_cam_mm + np.array([sign * ipd_half, 0.0, 0.0]))
            d = spot - eye_arm
            cx, cy, cz = ROT.T @ (d / np.linalg.norm(d))
            vectors.append((-cz, cx, -cy))  # head-frame vector that the logger maps back to (cx, cy, cz)
        log_live_gaze_vectors(path, vectors[0], vectors[1], *head_cam_mm, 180.0, 0.0, 0.0, ipd_half, ipd_half)
        time.sleep(0.03)


# Reads the log, ignoring a half-written file (the writer truncates it every frame) - function

def read_stable(path, last):
    data = read_log(path)
    return data if data and "aruco_pos_mm" in data else last


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=str(DEFAULT_LOG))
    parser.add_argument("--demo", action="store_true", help="write synthetic data to a temp file and watch it")
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--snapshot", help="render one frame to this PNG and exit")
    output.add_argument("--print-target", action="store_true",
                        help="print the current arm target as x, y, z in inches and exit")
    args = parser.parse_args()

    path, stop = args.file, threading.Event()
    if args.demo:
        path = str(Path(tempfile.gettempdir()) / "demo_combined_vectors.txt")
        threading.Thread(target=demo_writer, args=(path, stop), daemon=True).start()
        time.sleep(0.4)

    if args.print_target:
        target, reason = arm_command_target(read_log(path))
        stop.set()
        if target is None:
            print(f"No arm target: {reason}.", file=sys.stderr)
            return 1
        print(format_arm_target_inches(target))
        return 0

    viewer = CombinedViewer()
    last = None
    if args.snapshot:
        for _ in range(20):
            last = read_stable(path, last)
            if last:
                break
            time.sleep(0.05)
        cv2.imwrite(args.snapshot, viewer.render(last))
        stop.set()
        return

    cv2.namedWindow("gaze + arm 3d")
    cv2.setMouseCallback("gaze + arm 3d", viewer.on_mouse)
    while True:
        last = read_stable(path, last)
        cv2.imshow("gaze + arm 3d", viewer.render(last))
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
    sys.exit(main())
