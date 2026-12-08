# Import dependencies

from collections import deque
from dataclasses import dataclass
import math
import time

import cv2
import numpy as np

from calibration import _ellipse_points


# Stores pye3d eye model outputs - data class

@dataclass(frozen=True)
class EyeModelEstimate:
    ready: bool
    eye_center_mm: tuple[float, float, float] | None
    pupil_center_mm: tuple[float, float, float] | None
    pupil_diameter_mm: float | None
    pupil_confidence: float
    model_confidence: float | None
    update_time_ms: float
    projected_eye_sphere: tuple | None
    projected_eye_center: tuple[float, float] | None
    projected_pupil_center: tuple[float, float] | None
    status: str


# Checks pye3d coordinate output contains valid XYZ values - function

def _finite_triplet(value):
    try:
        result = tuple(float(component) for component in value)
    except (TypeError, ValueError):
        return None
    if len(result) != 3 or not all(math.isfinite(component) for component in result):
        return None
    return result


# Calculates unit gaze from the eye center toward the pupil center - function

def gaze_direction_from_eye_model(estimate):
    if estimate is None or not estimate.ready:
        return None
    eye_center = _finite_triplet(estimate.eye_center_mm)
    pupil_center = _finite_triplet(estimate.pupil_center_mm)
    if eye_center is None or pupil_center is None:
        return None

    direction = tuple(pupil - eye for pupil, eye in zip(pupil_center, eye_center))
    length = math.hypot(*direction)
    if not math.isfinite(length) or length <= 1e-12:
        return None
    return tuple(component / length for component in direction)


def _finite_point(value):
    try:
        result = tuple(float(component) for component in value)
    except (TypeError, ValueError):
        return None
    if len(result) != 2 or not all(math.isfinite(component) for component in result):
        return None
    return result


def _opencv_ellipse(value):
    if not isinstance(value, dict):
        return None
    center = _finite_point(value.get("center"))
    axes = _finite_point(value.get("axes"))
    try:
        angle = float(value.get("angle"))
    except (TypeError, ValueError):
        return None
    if (
        center is None
        or axes is None
        or axes[0] <= 0
        or axes[1] <= 0
        or not math.isfinite(angle)
    ):
        return None
    return center, axes, angle


# Converts a pupil ellipse already in model image coordinates to pye3d format.

def _pye3d_ellipse(ellipse):
    try:
        (center_x, center_y), (axis_0, axis_1), angle = ellipse
        center_x, center_y, axis_0, axis_1, angle = map(
            float,
            (center_x, center_y, axis_0, axis_1, angle),
        )
    except (TypeError, ValueError) as error:
        raise ValueError("ellipse must use OpenCV fitEllipse format") from error
    if not all(
        math.isfinite(value)
        for value in (center_x, center_y, axis_0, axis_1, angle)
    ) or axis_0 <= 0 or axis_1 <= 0:
        raise ValueError("ellipse must contain finite positive axes")
    if axis_0 > axis_1:
        axis_0, axis_1 = axis_1, axis_0
        angle += 90.0

    return {
        "center": (center_x, center_y),
        "axes": (axis_0, axis_1),
        "angle": angle % 180.0,
    }


# Flags split-second pupil confidence dips so the previous estimate can be held - class

class ConfidenceDipFilter:
    def __init__(self, window=60, sigmas=4.0, min_samples=15, min_std=0.02, max_hold=10):
        self.history = deque(maxlen=window)
        self.sigmas = sigmas
        self.min_samples = min_samples
        self.min_std = min_std
        self.max_hold = max_hold
        self.held = 0

    def reset(self):
        self.history.clear()
        self.held = 0

    # True if confidence is below mean - sigmas * std of the last window frames. Dips are kept out of
    # the history, and a dip lasting more than max_hold frames is accepted as real - function

    def is_dip(self, confidence):
        confidence = float(confidence)
        if len(self.history) >= self.min_samples and self.held < self.max_hold:
            values = np.fromiter(self.history, dtype=np.float64)
            if confidence < values.mean() - self.sigmas * max(values.std(), self.min_std):
                self.held += 1
                return True
        if self.held >= self.max_hold:
            self.history.clear()  # sustained drop is real: relearn the baseline from here
        self.held = 0
        self.history.append(confidence)
        return False


# Creates one pye3d eye model estimator - class

class EyeModelEstimator:
    def __init__(self, calibration, min_confidence):
        try:
            from pye3d.detector_3d import CameraModel, Detector3D, DetectorMode
        except ImportError as error:
            raise RuntimeError("pye3d is not installed") from error

        matrix = np.asarray(calibration.video_camera_matrix, dtype=np.float64)
        if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
            raise ValueError("camera matrix must be finite and 3x3")
        self.width, self.height = (
            int(value) for value in calibration.video_size
        )
        if self.width <= 0 or self.height <= 0:
            raise ValueError("processed video dimensions must be positive")
        self.calibration = calibration
        self.fx = float(matrix[0, 0])
        self.fy = float(matrix[1, 1])
        self.cx = float(matrix[0, 2])
        self.cy = float(matrix[1, 2])
        self.focal_length = (self.fx + self.fy) / 2.0
        self.model_scale = self.focal_length / np.array([self.fx, self.fy])
        self.model_origin = np.array([self.width / 2.0, self.height / 2.0])
        self.principal_point = np.array([self.cx, self.cy])
        self.frame_maps = calibration.centered_remap(self.focal_length)
        self.min_confidence = float(min_confidence)
        if not 0.0 <= self.min_confidence <= 1.0:
            raise ValueError("minimum confidence must be between zero and one")

        camera = CameraModel(
            focal_length=self.focal_length,
            resolution=(self.width, self.height),
        )
        self.detector = Detector3D(
            camera=camera,
            threshold_swirski=max(0.0, self.min_confidence - 1e-6),
            threshold_short_term=self.min_confidence,
            threshold_long_term=self.min_confidence,
            long_term_mode=DetectorMode.blocking,
        )
        self.last_timestamp = None
        self.last_ellipse = None

    def reset(self):
        self.detector.reset()
        self.last_timestamp = None
        self.last_ellipse = None

    # Freezes the pye3d long-term eye sphere so the eye center stops moving - property
    # (reset() rebuilds the detector, which also unlocks it)

    @property
    def eye_center_locked(self):
        return self.detector.is_long_term_model_frozen

    @eye_center_locked.setter
    def eye_center_locked(self, locked):
        self.detector.is_long_term_model_frozen = bool(locked)

    def _is_geometric_outlier(self, ellipse, timestamp_s):
        if self.last_ellipse is None:
            return False
        elapsed = timestamp_s - self.last_timestamp
        # Let the detector reacquire after a blink or a sustained position change.
        if elapsed > 0.25:
            return False
        (x, y), (minor, major), angle = ellipse
        (last_x, last_y), (last_minor, last_major), last_angle = self.last_ellipse
        if math.hypot(x - last_x, y - last_y) > 0.35 * last_major + 2200 * elapsed:
            return True
        if max(major / last_major, last_major / major) > 1.45 + 3 * elapsed:
            return True
        if max(minor / last_minor, last_minor / minor) > 1.8 + 5 * elapsed:
            return True
        # Angle from a nearly circular contour is poorly defined.
        angle_change = abs((angle - last_angle + 90) % 180 - 90)
        return max(minor / major, last_minor / last_major) < 0.75 and (
            angle_change > 45 + 360 * elapsed
        )

    def _empty(
        self,
        pupil_confidence,
        status,
        elapsed_ms=0.0,
        model_confidence=None,
    ):
        return EyeModelEstimate(
            ready=False,
            eye_center_mm=None,
            pupil_center_mm=None,
            pupil_diameter_mm=None,
            pupil_confidence=float(pupil_confidence),
            model_confidence=model_confidence,
            update_time_ms=float(elapsed_ms),
            projected_eye_sphere=None,
            projected_eye_center=None,
            projected_pupil_center=None,
            status=status,
        )

    # Updates pye3d temporal eye model - function

    def update(self, corrected_ellipse, pupil_confidence, timestamp_s, frame):
        pupil_confidence = float(pupil_confidence)
        timestamp_s = float(timestamp_s)
        if not math.isfinite(pupil_confidence) or not 0.0 <= pupil_confidence <= 1.0:
            raise ValueError("pupil confidence must be between zero and one")
        if not math.isfinite(timestamp_s) or timestamp_s < 0:
            raise ValueError("pye3d timestamp must be finite and nonnegative")
        if corrected_ellipse is None:
            return self._empty(pupil_confidence, "no pupil")
        if pupil_confidence < self.min_confidence:
            return self._empty(pupil_confidence, "low pupil confidence")
        if self.last_timestamp is not None and timestamp_s <= self.last_timestamp:
            raise ValueError("pye3d timestamps must strictly increase")

        if frame.ndim == 3:
            grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif frame.ndim == 2:
            grayscale = frame
        else:
            raise ValueError("processed frame must be a grayscale or BGR image")
        if grayscale.shape != (self.height, self.width):
            raise ValueError("full processed frame has the wrong dimensions for pye3d")
        if grayscale.dtype != np.uint8:
            raise ValueError("full processed grayscale frame must use uint8 pixels")

        points = (_ellipse_points(corrected_ellipse, 72) - self.principal_point)
        points = points * self.model_scale + self.model_origin
        model_ellipse = cv2.fitEllipse(points.astype(np.float32))
        ellipse = _pye3d_ellipse(model_ellipse)
        x, y = ellipse["center"]
        if not (0 <= x < self.width and 0 <= y < self.height):
            return self._empty(pupil_confidence, "pupil outside camera model")
        geometry = (ellipse["center"], ellipse["axes"], ellipse["angle"])
        if self._is_geometric_outlier(geometry, timestamp_s):
            return self._empty(pupil_confidence, "pupil geometry outlier")
        datum = {
            "ellipse": ellipse,
            "diameter": ellipse["axes"][1],
            "location": ellipse["center"],
            "confidence": pupil_confidence,
            "timestamp": timestamp_s,
            "norm_pos": (
                ellipse["center"][0] / self.width,
                1.0 - ellipse["center"][1] / self.height,
            ),
            "method": "custom-ml",
        }

        started = time.perf_counter()
        model_frame = cv2.remap(grayscale, *self.frame_maps, cv2.INTER_LINEAR)
        raw = self.detector.update_and_detect(
            datum,
            model_frame,
            apply_refraction_correction=False,
        )
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        self.last_timestamp = timestamp_s
        self.last_ellipse = geometry
        if not isinstance(raw, dict):
            return self._empty(pupil_confidence, "pye3d warming", elapsed_ms)

        return self._result(raw, pupil_confidence, elapsed_ms)

    # Returns eye center, pupil center, pupil diameter, pupil confidence, model confidence, and update time - function

    def _result(self, raw, pupil_confidence, elapsed_ms):
        eye_center = _finite_triplet(raw.get("sphere", {}).get("center"))
        pupil_center = _finite_triplet(raw.get("circle_3d", {}).get("center"))
        try:
            pupil_diameter = float(raw["diameter_3d"])
        except (KeyError, TypeError, ValueError):
            pupil_diameter = math.nan
        try:
            model_confidence = float(raw["model_confidence"])
        except (KeyError, TypeError, ValueError):
            model_confidence = None
        if model_confidence is not None and not math.isfinite(model_confidence):
            model_confidence = None

        valid_geometry = (
            eye_center is not None
            and pupil_center is not None
            and eye_center[2] > 0
            and pupil_center[2] > 0
            and math.isfinite(pupil_diameter)
            and pupil_diameter > 0
        )
        if not valid_geometry:
            return self._empty(
                pupil_confidence,
                "pye3d warming",
                elapsed_ms,
                model_confidence,
            )

        projected_sphere = _opencv_ellipse(raw.get("projected_sphere"))
        display_sphere = None
        if projected_sphere is not None:
            points = (_ellipse_points(projected_sphere, 72) - self.model_origin)
            points = points / self.model_scale + self.principal_point
            display_sphere = cv2.fitEllipse(
                self.calibration.distort_points(points).astype(np.float32)
            )
        # Project the actual 3D centers used by the unit gaze vector.
        normalized = np.array([
            (x / z, y / z) for x, y, z in (eye_center, pupil_center)
        ])
        display_eye, display_pupil = self.calibration.distort_points(
            normalized * (self.fx, self.fy) + self.principal_point
        )

        return EyeModelEstimate(
            ready=True,
            eye_center_mm=eye_center,
            pupil_center_mm=pupil_center,
            pupil_diameter_mm=pupil_diameter,
            pupil_confidence=float(pupil_confidence),
            model_confidence=model_confidence,
            update_time_ms=float(elapsed_ms),
            projected_eye_sphere=display_sphere,
            projected_eye_center=tuple(display_eye),
            projected_pupil_center=tuple(display_pupil),
            status="ready",
        )
