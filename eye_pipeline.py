# Import dependencies

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import cv2
import numpy as np


# Import Scripts

from calibration import CameraCalibration, VALID_ROTATIONS
from combined_viewer_3d import arm_command_target
from data_logger import DataLogger
from eye_model_estimation import ConfidenceDipFilter, EyeModelEstimator, gaze_direction_from_eye_model
from feature_output import (
    create_output_frame,
    print_frame_features,
    print_gaze_point,
    print_gaze_vectors,
)
from collections import deque
from gaze_estimation import GazeEstimator, calibrate_camera_yaw, camera_to_head_rotation
from pupil_detection import PupilSearch, load_pupil_detector
from video_preparation import (
    frame_dimensions,
    resolve_roi,
    rotate_frame,
    rotated_video_dimensions,
    select_eye_media,
    setup_rotation_gui,
)
from arm_communication import ARM_TARGET_PATH, send_arm_target_file, write_arm_target_file
from video_sources import DirectWebcamSource, DummyEyeSource, EyeStream, VideoFileSource, open_video_sources
from debug_tools.profiler import Profiler
from coord_convert import base_camera_direction_to_head, log_live_gaze_vectors
import tracker


HERE = Path(__file__).resolve().parent

# Debug tool presets
PROFILE = False
profiler = Profiler(PROFILE)

# Eye camera source configuration. This is independent of BASE_CAMERA_MODE, so
# the eye cameras can be network streams while the ArUco camera remains USB.
# "usb" uses local USB indices, "stream" uses IP/port streams, and "file" uses images or recordings.
EYE_CAMERA_MODE = "usb"  # "usb", "stream", or "file"


# Eye camera images are mirrored, so each frame is flipped horizontally before processing. ROIs are set on the flipped frame
FLIP_FRAMES = False  # was True


# Camera enable presets: set to False (or set index to None) to ignore a camera
ENABLE_LEFT_EYE = True
ENABLE_RIGHT_EYE = True

# Direct USB camera index presets. Only used when EYE_CAMERA_MODE = "usb"
LEFT_CAMERA_INDEX = 2
RIGHT_CAMERA_INDEX = 1


# Live stream preset variables. Each webcam_stream.py must already be running before eye_pipeline is run
# Only used when EYE_CAMERA_MODE = "stream". Use the sender machine's IP and
# the port passed to webcam_stream.py for each eye camera.
# The left sender runs on this same computer, so loopback avoids hotspot routing.
LEFT_STREAM_HOST = "172.20.10.14"
LEFT_STREAM_PORT = 5555
RIGHT_STREAM_HOST = "172.20.10.6"
RIGHT_STREAM_PORT = 5555
STREAM_TIMEOUT_S = 5.0


# Left and right image/video path presets. Only used when EYE_CAMERA_MODE = "file"
LEFT_VIDEO_PATH = r"/Users/saidirisina/Downloads/2026-11-02 19-18-49_eye.mp4"
RIGHT_VIDEO_PATH = None


# Mirrored eye ROIs for upright 1920×1080 frames, with room for gaze
# travel and camera fit. Values are (x, y, width, height), or None for the whole frame. (600, 40, 1080, 720)
LEFT_ROI = None
LEFT_FRAME_ROTATION = "none"
LEFT_CALIBRATION_ROTATION = "none"
# (240, 40, 1080, 720)
RIGHT_ROI = None
RIGHT_FRAME_ROTATION = "none"
RIGHT_CALIBRATION_ROTATION = "none"

# Camera calibration file preset variables
LEFT_CALIBRATION_PATH = HERE / "camera_calibration.npz"
RIGHT_CALIBRATION_PATH = HERE / "camera_calibration.npz"


# Pupil detection and pye3d preset variables
MODEL_PATH = HERE / "models" / "finetuned_2026-08-25" / "pupil_unet_best.pt"
DEVICE = "mps"
MASK_THRESHOLD = 0.5
MIN_CONFIDENCE = 0.60


# Person preset variables. Eye height is a percentage of standing height unless set directly
PERSON_HEIGHT_MM = 48 * 25.4
EYE_HEIGHT_RATIO = 1
EYE_HEIGHT_MM = PERSON_HEIGHT_MM * EYE_HEIGHT_RATIO
IPD_MM = 70.0
# The ArUco marker position is treated as the midpoint between the eyes.
# Positive head-frame Y points toward the wearer's left.
LEFT_EYE_OFFSET_FROM_ARUCO_MM = IPD_MM / 2.0
RIGHT_EYE_OFFSET_FROM_ARUCO_MM = IPD_MM / 2.0

# Eye-camera mounting rotation into the shared head frame.
CAMERA_YAW_DEG = 25  # left eye camera (default 35.0)
RIGHT_CAMERA_YAW_DEG = 25  # right eye camera (default 35.0)
CAMERA_PITCH_DEG = 0.0


# Gaze point preset variables. Tolerance is the largest allowed gap between left and right gaze rays
GAZE_TOLERANCE_MM = 40.0
MIN_GAZE_DISTANCE_MM = 100.0
MAX_GAZE_DISTANCE_MM = 1000.0


# Output preset variables
TEXT_OUTPUT = True
SAVE_DATA = True
DATA_OUTPUT_PATH = HERE / "eye_data.csv"
WAIT_MS = 1
MAX_FRAMES = 0

# Base camera / ArUco tracking presets
ENABLE_BASE_CAM_TRACKER = True
# The ArUco base camera has its own source mode, separate from the eye cameras.
# Currently the tracker accepts a directly connected USB camera only.
BASE_CAMERA_MODE = "usb"
BASE_CAM_INDEX = 0
BASE_CAM_WIDTH = 1920
BASE_CAM_HEIGHT = 1080
BASE_CALIBRATION_PATH = HERE / "base_camera_calibration.npz"
BASE_FOCUS_STEPS = (0.0, 28.0, 57.0, 85.0, 113.0, 142.0, 170.0, 198.0, 227.0, 255.0)
BASE_FOCUS_SETTLE_FRAMES = 0
BASE_FOCUS_HOLD_FRAMES = 5
ARUCO_MARKER_ID = 1
ARUCO_MARKER_MM = 20.0
ARUCO_THRESHOLD = False
ARUCO_DEBLUR = False
LIVE_GAZE_LOG_PATH = HERE / "live_gaze_vectors.txt"
# Opens combined_viewer_3d.py (gaze + arm) in its own process with the pipeline. It only reads the log file above, so it adds no work to the frame loop
ENABLE_3D_VIEWER = True


# Opens live eye streams or recorded eye videos depending on video source preset - function

def open_eye_sources():
    if EYE_CAMERA_MODE == "usb":
        if ENABLE_LEFT_EYE and LEFT_CAMERA_INDEX is not None:
            left_source = DirectWebcamSource(LEFT_CAMERA_INDEX, "left", FLIP_FRAMES)
        else:
            left_source = DummyEyeSource("left")

        if ENABLE_RIGHT_EYE and RIGHT_CAMERA_INDEX is not None:
            right_source = DirectWebcamSource(RIGHT_CAMERA_INDEX, "right", FLIP_FRAMES)
        else:
            right_source = DummyEyeSource("right")
        return left_source, right_source

    if EYE_CAMERA_MODE == "stream":
        if ENABLE_LEFT_EYE:
            left_source = EyeStream(LEFT_STREAM_HOST, LEFT_STREAM_PORT, "left", STREAM_TIMEOUT_S, FLIP_FRAMES)
        else:
            left_source = DummyEyeSource("left")

        if ENABLE_RIGHT_EYE:
            right_source = EyeStream(RIGHT_STREAM_HOST, RIGHT_STREAM_PORT, "right", STREAM_TIMEOUT_S, FLIP_FRAMES)
        else:
            right_source = DummyEyeSource("right")
        return left_source, right_source

    if EYE_CAMERA_MODE == "file":
        left_path = None
        right_path = None
        if ENABLE_LEFT_EYE:
            left_path = select_eye_media(LEFT_VIDEO_PATH, "left")
            if left_path is None:
                return None, None
        if ENABLE_RIGHT_EYE:
            right_path = select_eye_media(RIGHT_VIDEO_PATH, "right")
            if right_path is None:
                return None, None
        return open_video_sources(
            left_path,
            right_path,
            ENABLE_LEFT_EYE,
            ENABLE_RIGHT_EYE,
            FLIP_FRAMES,
        )

    raise ValueError(
        f"unsupported EYE_CAMERA_MODE: {EYE_CAMERA_MODE!r}; "
        "expected 'usb', 'stream', or 'file'"
    )


# Organizes run order for one time actions before Frame Loop - function

def run_pipeline(playback=None):
    left_source = None
    right_source = None
    data_logger = None
    viewer_process = None
    playback_dir = None
    try:
        if playback is None:
            write_arm_target_file(ARM_TARGET_PATH, None)
            left_source, right_source = open_eye_sources()
        else:
            left_source, right_source = open_video_sources(*playback.playback, True, True, FLIP_FRAMES)
        if left_source is None:
            return

        left_preview = left_source.preview_frame()
        right_preview = right_source.preview_frame()
        if playback is None:
            (
                left_frame_rotation,
                right_frame_rotation,
                left_calibration_rotation,
                right_calibration_rotation,
            ) = setup_rotation_gui(
                left_preview, right_preview, LEFT_ROI, RIGHT_ROI,
                LEFT_FRAME_ROTATION, RIGHT_FRAME_ROTATION,
                LEFT_CALIBRATION_ROTATION, RIGHT_CALIBRATION_ROTATION,
            )
        else:
            left_frame_rotation = playback.left_rotation
            right_frame_rotation = playback.right_rotation
            left_calibration_rotation = right_calibration_rotation = "none"

        left_source_size = frame_dimensions(left_preview)
        right_source_size = frame_dimensions(right_preview)
        left_size = rotated_video_dimensions(
            left_source_size,
            left_frame_rotation,
        )
        right_size = rotated_video_dimensions(
            right_source_size,
            right_frame_rotation,
        )

        left_calibration = None
        right_calibration = None
        if ENABLE_LEFT_EYE or playback is not None:
            left_calibration = CameraCalibration.load(
                LEFT_CALIBRATION_PATH,
                left_calibration_rotation,
                left_frame_rotation,
            )
            left_calibration.validate_video_dimensions(
                left_source_size,
                left_size,
                "left",
            )
        if ENABLE_RIGHT_EYE or playback is not None:
            right_calibration = CameraCalibration.load(
                RIGHT_CALIBRATION_PATH,
                right_calibration_rotation,
                right_frame_rotation,
            )
            right_calibration.validate_video_dimensions(
                right_source_size,
                right_size,
                "right",
            )

        pupil_detector = load_pupil_detector(
            MODEL_PATH,
            device=DEVICE,
            mask_threshold=MASK_THRESHOLD,
        )
        left_eye_model = (
            EyeModelEstimator(
                left_calibration,
                min_confidence=MIN_CONFIDENCE,
            )
            if left_calibration is not None
            else None
        )
        right_eye_model = (
            EyeModelEstimator(
                right_calibration,
                min_confidence=MIN_CONFIDENCE,
            )
            if right_calibration is not None
            else None
        )
        gaze_estimator = GazeEstimator(
            ipd_mm=IPD_MM,
            eye_height_mm=EYE_HEIGHT_MM,
            camera_yaw_deg=CAMERA_YAW_DEG,
            right_camera_yaw_deg=RIGHT_CAMERA_YAW_DEG,
            camera_pitch_deg=CAMERA_PITCH_DEG,
            tolerance_mm=GAZE_TOLERANCE_MM,
            min_distance_mm=MIN_GAZE_DISTANCE_MM,
            max_distance_mm=MAX_GAZE_DISTANCE_MM,
        )

        if SAVE_DATA and playback is None:
            data_logger = DataLogger(DATA_OUTPUT_PATH)

        # Base camera tracker initialization
        base_cap = None
        base_matrix = None
        base_distortion = None
        aruco_detector = None
        stepped_focus = None
        if ENABLE_BASE_CAM_TRACKER and playback is None:
            try:
                if BASE_CAMERA_MODE != "usb":
                    raise ValueError(
                        f"unsupported BASE_CAMERA_MODE: {BASE_CAMERA_MODE!r}; "
                        "the ArUco tracker currently supports 'usb'"
                    )
                base_cap = cv2.VideoCapture(BASE_CAM_INDEX)
                base_cap.set(cv2.CAP_PROP_FRAME_WIDTH, BASE_CAM_WIDTH)
                base_cap.set(cv2.CAP_PROP_FRAME_HEIGHT, BASE_CAM_HEIGHT)
                if base_cap.isOpened():
                    tracker.lock_camera_focus(base_cap)
                    stepped_focus = tracker.SteppedAutofocus(
                        base_cap,
                        BASE_FOCUS_STEPS,
                        settle_frames=BASE_FOCUS_SETTLE_FRAMES,
                        hold_frames=BASE_FOCUS_HOLD_FRAMES,
                    )
                if base_cap.isOpened() and BASE_CALIBRATION_PATH.exists():
                    base_matrix, base_distortion = tracker.camera_model(
                        BASE_CALIBRATION_PATH, (BASE_CAM_WIDTH, BASE_CAM_HEIGHT)
                    )
                    aruco_detector = tracker.detector(ARUCO_MARKER_ID)
                elif not base_cap.isOpened():
                    print(f"Warning: Base camera index {BASE_CAM_INDEX} could not be opened.")
                    base_cap = None
            except Exception as e:
                print(f"Base camera tracker setup failed: {e}")
                base_cap = None

        print("\nBase camera / ArUco settings")
        print(f"  enabled: {ENABLE_BASE_CAM_TRACKER and playback is None}")
        print(f"  mode: {BASE_CAMERA_MODE}")
        print(f"  USB camera: {BASE_CAM_INDEX} ({BASE_CAM_WIDTH}x{BASE_CAM_HEIGHT})")
        print(f"  marker: ID {ARUCO_MARKER_ID}, {ARUCO_MARKER_MM:g} mm")
        print(f"  calibration: {BASE_CALIBRATION_PATH}")
        print(f"  grayscale: True, threshold: {ARUCO_THRESHOLD}")
        print(f"  deblur: {ARUCO_DEBLUR}")
        aruco_params = tracker.detector_parameters()
        print(
            "  relaxed detection: "
            f"min perimeter {aruco_params.minMarkerPerimeterRate}, "
            f"border error {aruco_params.maxErroneousBitsInBorderRate}, "
            f"error correction {aruco_params.errorCorrectionRate}"
        )
        print(
            f"  stepped focus: {BASE_FOCUS_STEPS}; settle "
            f"{BASE_FOCUS_SETTLE_FRAMES} frames; hold {BASE_FOCUS_HOLD_FRAMES} frames\n"
        )

        # Reset / initialize live log file
        gaze_log_path = LIVE_GAZE_LOG_PATH
        if playback is not None:
            playback_dir = TemporaryDirectory(prefix="eye-tracker-playback-")
            gaze_log_path = Path(playback_dir.name) / "gaze.txt"
        with open(gaze_log_path, "w", encoding="utf-8") as f:
            f.write("# Live Gaze Vectors and ArUco Pose Log\n")

        if ENABLE_3D_VIEWER:
            viewer_process = subprocess.Popen(
                [sys.executable, str(HERE / "combined_viewer_3d.py"), "--file", str(gaze_log_path)]
            )

        process_frame_loop(
            left_source,
            right_source,
            left_frame_rotation,
            right_frame_rotation,
            left_calibration,
            right_calibration,
            pupil_detector,
            left_eye_model,
            right_eye_model,
            gaze_estimator,
            data_logger,
            base_cap=base_cap,
            base_matrix=base_matrix,
            base_distortion=base_distortion,
            aruco_detector=aruco_detector,
            stepped_focus=stepped_focus,
            playback=playback,
            gaze_log_path=gaze_log_path,
        )
    finally:
        if viewer_process is not None and viewer_process.poll() is None:
            viewer_process.terminate()
        if playback_dir is not None:
            playback_dir.cleanup()
        if 'base_cap' in locals() and base_cap is not None:
            base_cap.release()
        if data_logger is not None:
            data_logger.close()
        if left_source is not None:
            left_source.release()
        if right_source is not None:
            right_source.release()
        cv2.destroyAllWindows()


# Organizes run order for all Frame Loop actions. Takes both eyes as inputs and interweaves function calls for both eyes to reduce latency between
# R and L eye outputs - function

def process_frame_loop(
    left_source,
    right_source,
    left_frame_rotation,
    right_frame_rotation,
    left_calibration,
    right_calibration,
    pupil_detector,
    left_eye_model,
    right_eye_model,
    gaze_estimator,
    data_logger=None,
    base_cap=None,
    base_matrix=None,
    base_distortion=None,
    aruco_detector=None,
    stepped_focus=None,
    playback=None,
    gaze_log_path=LIVE_GAZE_LOG_PATH,
    arm_target_path=ARM_TARGET_PATH,
):
    frame_index = 0
    aruco_deblurrer = None
    left_enabled = left_eye_model is not None
    right_enabled = right_eye_model is not None
    left_search, right_search = PupilSearch(), PupilSearch()
    left_dip_filter, right_dip_filter = ConfidenceDipFilter(), ConfidenceDipFilter()
    left_estimate = right_estimate = None
    recent_raw = {"left": deque(maxlen=15), "right": deque(maxlen=15)}
    previous_left_roi = previous_right_roi = None
    if left_enabled:
        cv2.namedWindow("Left Eye", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    if right_enabled:
        cv2.namedWindow("Right Eye", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    if playback is not None:
        for index, (name, rotation) in enumerate((
            ("Left Eye", left_frame_rotation), ("Right Eye", right_frame_rotation),
        )):
            portrait = rotation in ("clockwise", "counterclockwise")
            cv2.resizeWindow(name, 350 if portrait else 540, 622 if portrait else 304)
            cv2.moveWindow(name, 30 + index * 420, 55)
        print("Playing recorded eyes in a loop. Press Space to pause or Q to quit.", flush=True)
    while True:
        left_frame, left_timestamp_s = left_source.read()
        right_frame, right_timestamp_s = right_source.read()
        if left_frame is None or right_frame is None:
            if playback is None:
                write_arm_target_file(arm_target_path, None)
            file_ended = (
                (left_frame is None and isinstance(left_source, VideoFileSource))
                or (right_frame is None and isinstance(right_source, VideoFileSource))
            )
            if file_ended:
                if playback is None or frame_index == 0:
                    break
                left_source.rewind()
                right_source.rewind()
                left_eye_model.reset()
                right_eye_model.reset()
                left_dip_filter.reset()
                right_dip_filter.reset()
                left_estimate = right_estimate = None
                left_search.reset()
                right_search.reset()
                frame_index = 0
                print("Replaying both eye recordings from frame 0.", flush=True)
                continue
            # Dropped/late frame: keep running, only 'q' stops the pipeline
            print(
                f"Missing frame at index {frame_index}: "
                f"left {'missing' if left_frame is None else 'ok'}, "
                f"right {'missing' if right_frame is None else 'ok'}"
            )
            if cv2.waitKey(WAIT_MS) & 0xFF == ord("q"):
                print(f"Pipeline stopped at frame {frame_index}: 'q' pressed")
                break
            continue

        # Start frame loop profiler
        profiler.start()

        if left_enabled:
            left_frame = rotate_frame(left_frame, left_frame_rotation)
        if right_enabled:
            right_frame = rotate_frame(right_frame, right_frame_rotation)

        # Time of the newer frame in the left and right frame pair
        timestamp_s = max(left_timestamp_s, right_timestamp_s)

        profiler.clear()

        left_roi = resolve_roi(playback.left_roi if playback is not None else LEFT_ROI, left_frame)
        right_roi = resolve_roi(playback.right_roi if playback is not None else RIGHT_ROI, right_frame)
        if left_enabled and previous_left_roi is not None and left_roi != previous_left_roi:
            left_eye_model.reset()
            left_dip_filter.reset()
            left_estimate = None
        if right_enabled and previous_right_roi is not None and right_roi != previous_right_roi:
            right_eye_model.reset()
            right_dip_filter.reset()
            right_estimate = None
        previous_left_roi, previous_right_roi = left_roi, right_roi

        left_pupil = pupil_detector.detect(left_frame, left_roi, left_search) if left_enabled else None
        right_pupil = pupil_detector.detect(right_frame, right_roi, right_search) if right_enabled else None

        profiler.checkpoint("Pupil Detection")

        left_corrected_ellipse = (
            left_calibration.undistort_ellipse(left_pupil.ellipse)
            if left_enabled
            else None
        )
        right_corrected_ellipse = (
            right_calibration.undistort_ellipse(right_pupil.ellipse)
            if right_enabled
            else None
        )

        profiler.checkpoint("Pupil Undistortion")

        # A sudden pupil confidence dip (> 4 std below the last 60 frames) keeps the previous frame's estimate
        left_dip = left_enabled and left_dip_filter.is_dip(left_pupil.confidence) and left_estimate is not None
        right_dip = right_enabled and right_dip_filter.is_dip(right_pupil.confidence) and right_estimate is not None

        left_estimate = (
            left_estimate if left_dip else left_eye_model.update(
                left_corrected_ellipse,
                left_pupil.confidence,
                left_timestamp_s,
                left_frame,
            )
            if left_enabled
            else None
        )
        right_estimate = (
            right_estimate if right_dip else right_eye_model.update(
                right_corrected_ellipse,
                right_pupil.confidence,
                right_timestamp_s,
                right_frame,
            )
            if right_enabled
            else None
        )

        for side, estimate, dip in (("left", left_estimate, left_dip), ("right", right_estimate, right_dip)):
            raw = None if dip else gaze_direction_from_eye_model(estimate)
            if raw is not None:
                recent_raw[side].append(raw)

        profiler.checkpoint("Eye Model Update")

        left_direction = gaze_estimator.head_gaze_direction(
            left_estimate, gaze_estimator.left_rotation
        )
        right_direction = gaze_estimator.head_gaze_direction(
            right_estimate, gaze_estimator.right_rotation
        )

        gaze = gaze_estimator.estimate(left_estimate, right_estimate)
        if playback is not None:
            # The recordings contain no ArUco pose. Display the measured directions
            # from a fixed head pose in the 3D viewer.
            log_live_gaze_vectors(
                gaze_log_path, left_direction, right_direction,
                0.0, 0.0, 1400.0, 180.0, 0.0, 0.0,
                LEFT_EYE_OFFSET_FROM_ARUCO_MM, RIGHT_EYE_OFFSET_FROM_ARUCO_MM,
            )

        profiler.checkpoint("Gaze Point")

        # Track ArUco marker from base camera and log vectors
        base_display_frame = None
        arm_snapshot = None
        marker_angles = None
        if base_cap is not None and aruco_detector is not None:
            ok, base_frame = base_cap.read()
            if ok and base_frame is not None:
                if stepped_focus is not None:
                    stepped_focus.update(base_frame)
                gray = cv2.cvtColor(base_frame, cv2.COLOR_BGR2GRAY)
                detection_image = tracker.otsu_threshold(gray) if ARUCO_THRESHOLD else gray
                base_display_frame = cv2.cvtColor(detection_image, cv2.COLOR_GRAY2BGR)
                if ARUCO_DEBLUR:
                    # Build the FFT filters once, and rebuild only if the
                    # camera unexpectedly changes resolution.
                    if aruco_deblurrer is None or aruco_deblurrer.shape != gray.shape:
                        aruco_deblurrer = tracker.Deblurrer(gray.shape)
                    corners, ids, preprocessing_stage = tracker.detect_deblurred(
                        aruco_detector,
                        aruco_deblurrer,
                        gray,
                        ARUCO_MARKER_ID,
                        threshold=ARUCO_THRESHOLD,
                    )
                else:
                    corners, ids, _ = aruco_detector.detectMarkers(detection_image)
                    preprocessing_stage = "grayscale"

                cv2.putText(
                    base_display_frame,
                    f"ArUco preprocessing: {preprocessing_stage}",
                    (20, 75),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 255, 255),
                    2,
                )
                if stepped_focus is not None:
                    cv2.putText(
                        base_display_frame,
                        stepped_focus.status,
                        (20, 105),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.65,
                        (0, 255, 255),
                        2,
                    )
                if ids is not None:
                    cv2.aruco.drawDetectedMarkers(base_display_frame, corners, ids)
                    matches = np.flatnonzero(ids.flatten() == ARUCO_MARKER_ID)
                    if matches.size:
                        pose = tracker.estimate_pose(
                            corners[int(matches[0])],
                            ARUCO_MARKER_MM,
                            base_matrix,
                            base_distortion,
                        )
                        if pose is not None:
                            error, rvec, tvec = pose
                            xyz = tvec.ravel()
                            angles = tracker.euler_degrees(cv2.Rodrigues(rvec)[0])
                            marker_angles = tuple(float(a) for a in angles)
                            cv2.drawFrameAxes(
                                base_display_frame,
                                base_matrix,
                                base_distortion,
                                rvec,
                                tvec,
                                ARUCO_MARKER_MM * 0.5,
                                2,
                            )
                            cv2.putText(
                                base_display_frame,
                                f"ID {ARUCO_MARKER_ID}: X={xyz[0]:.1f} Y={xyz[1]:.1f} Z={xyz[2]:.1f} mm",
                                (20, 40),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                0.8,
                                (0, 255, 0),
                                2,
                            )
                            arm_snapshot = log_live_gaze_vectors(
                                gaze_log_path,
                                left_direction,
                                right_direction,
                                float(xyz[0]),
                                float(xyz[1]),
                                float(xyz[2]),
                                float(angles[0]),
                                float(angles[1]),
                                float(angles[2]),
                                LEFT_EYE_OFFSET_FROM_ARUCO_MM,
                                RIGHT_EYE_OFFSET_FROM_ARUCO_MM,
                            )
                else:
                    cv2.putText(
                        base_display_frame,
                        f"ID {ARUCO_MARKER_ID}: NOT DETECTED",
                        (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 0, 255),
                        2,
                    )
                    # Marker not currently visible in this frame
                    log_live_gaze_vectors(
                        gaze_log_path,
                        left_direction,
                        right_direction,
                        float("nan"),
                        float("nan"),
                        float("nan"),
                        float("nan"),
                        float("nan"),
                        float("nan"),
                        LEFT_EYE_OFFSET_FROM_ARUCO_MM,
                        RIGHT_EYE_OFFSET_FROM_ARUCO_MM,
                    )

        if playback is None:
            target, reason = arm_command_target(arm_snapshot)
            write_arm_target_file(arm_target_path, target)

        if data_logger is not None:
            data_logger.log_frame(
                frame_index,
                timestamp_s,
                left_eye_center=(left_estimate.eye_center_mm if left_estimate else None),
                left_gaze=gaze_direction_from_eye_model(left_estimate),
                right_eye_center=(right_estimate.eye_center_mm if right_estimate else None),
                right_gaze=gaze_direction_from_eye_model(right_estimate),
                gaze=gaze,
            )
            profiler.checkpoint("Data Logging")

        left_output = (
            create_output_frame(
                left_frame, "Left eye", left_roi, left_pupil, left_estimate, gaze
            )
            if left_enabled
            else None
        )
        right_output = (
            create_output_frame(
                right_frame, "Right eye", right_roi, right_pupil, right_estimate, gaze
            )
            if right_enabled
            else None
        )

        profiler.checkpoint("Visual Output")

        # Conditional to enable/disable text output depending on preset
        if TEXT_OUTPUT and playback is None:
            if left_enabled:
                print_frame_features("left", timestamp_s, left_estimate)
            if right_enabled:
                print_frame_features("right", timestamp_s, right_estimate)
            print_gaze_vectors(timestamp_s, left_direction, right_direction)
            print_gaze_point(timestamp_s, gaze)

        # To make windows resizeable and lock aspect ratio
        if base_display_frame is not None:
            cv2.namedWindow("Base Camera ArUco Tracker", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)

        profiler.clear()

        # Show each output eye window
        if left_enabled:
            cv2.imshow("Left Eye", left_output)
        if right_enabled:
            cv2.imshow("Right Eye", right_output)
        if base_display_frame is not None:
            cv2.imshow("Base Camera ArUco Tracker", base_display_frame)
        key = cv2.waitKey(WAIT_MS)
        if key & 0xFF == ord("q"):
            print(f"Pipeline stopped at frame {frame_index}: 'q' pressed")
            break

        # 'i': the person is staring at the base camera, so set each eye's yaw so its ray points at the camera
        if key & 0xFF == ord("i"):
            if arm_snapshot is None or marker_angles is None:
                print("Yaw calibration needs the ArUco marker visible this frame.")
            else:
                results = {}
                for side, sign in (("left", -1), ("right", 1)):
                    origin = arm_snapshot.get(f"{side}_origin_cam_mm")
                    if origin is None or len(recent_raw[side]) < 5:
                        print(f"Yaw calibration skipped: {side} eye has no steady gaze yet.")
                        continue
                    mean_raw = np.mean(recent_raw[side], axis=0)
                    to_camera = base_camera_direction_to_head(-np.asarray(origin), *marker_angles)
                    results[side] = calibrate_camera_yaw(mean_raw, to_camera, CAMERA_PITCH_DEG, sign)
                    yaw = results[side][0]
                    rotation = camera_to_head_rotation(yaw, CAMERA_PITCH_DEG, sign)
                    if side == "left":
                        gaze_estimator.left_rotation = rotation
                    else:
                        gaze_estimator.right_rotation = rotation
                if results:
                    print("Yaw calibrated to the base camera: " + ", ".join(
                        f"{'CAMERA_YAW_DEG' if s == 'left' else 'RIGHT_CAMERA_YAW_DEG'} = {y:.1f} "
                        f"(residual {e:.1f} deg)" for s, (y, e) in results.items()))

        # 'y' toggles locking both eye centers (pye3d sphere stops being refit)
        if key & 0xFF == ord("y"):
            models = [m for m in (left_eye_model, right_eye_model) if m is not None]
            lock = not all(m.eye_center_locked for m in models)
            for m in models:
                m.eye_center_locked = lock
            print(f"Eye centers {'LOCKED' if lock else 'unlocked'} at frame {frame_index}")

        # Freeze every displayed feed and stop reading new frames until Space
        # is pressed again. Keep polling so the windows remain responsive and
        # allow the pipeline to be stopped with q while paused.
        if key & 0xFF == ord(" "):
            print(f"Pipeline paused at frame {frame_index}; press Space to resume")
            while True:
                paused_key = cv2.waitKey(50) & 0xFF
                if paused_key == ord(" "):
                    print("Pipeline resumed")
                    break
                if paused_key == ord("q"):
                    print(f"Pipeline stopped at frame {frame_index}: 'q' pressed")
                    return

        frame_index += 1

        profiler.checkpoint("Window Display")

        # Only command a target computed from the current frame's marker pose.
        if playback is None and key & 0xFF == ord("g"):
            if target is None:
                print(f"No arm target: {reason}.")
            else:
                try:
                    sent = send_arm_target_file(arm_target_path)
                except (OSError, ValueError) as error:
                    print(f"Arm target could not be sent: {error}")
                else:
                    if sent is None:
                        print("Arm serial connection unavailable.")
                    else:
                        print(f"Sent arm target (in): {sent}")

        profiler.end()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--playback", nargs=2, metavar=("LEFT", "RIGHT"), type=Path,
                        help="replay two recorded eye videos with a fixed 3D viewer pose")
    for side in ("left", "right"):
        parser.add_argument(f"--{side}-rotation", choices=VALID_ROTATIONS, default="none")
        parser.add_argument(f"--{side}-roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    args = parser.parse_args()
    if args.playback:
        for path in args.playback:
            if not path.is_file():
                parser.error(f"eye video does not exist: {path}")
        for side in ("left", "right"):
            roi = getattr(args, f"{side}_roi")
            if roi is not None:
                setattr(args, f"{side}_roi", tuple(roi))
        run_pipeline(playback=args)
    else:
        run_pipeline()


if __name__ == "__main__":
    main()
