# Import dependencies

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.torch_version import TorchVersion


# Fixed image scale for the 1920×1080 eye-camera setup. Enlarging an ROI
# exposes more of this image to the detector without shrinking the pupil.
DETECTION_SCALE = 192.0 / 698.0
# Near-round pupils in the reference recordings have a ~225 px major axis.
# At a nominal 4 mm, that is ~56 px/mm. Bound a 2–8 mm pupil and
# allow a minor/major ratio down to 0.35 at the lower end.
MIN_PUPIL_AREA_PX = 3500
MAX_PUPIL_AREA_PX = 160000


class _ConvBlock(nn.Module):
    def __init__(self, input_channels, output_channels):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(input_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(output_channels, output_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(output_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs):
        return self.layers(inputs)


# Defines TinyUNet model used for pupil segmentation - class

class TinyUNet(nn.Module):
    def __init__(self, base_channels=16):
        super().__init__()
        channels = int(base_channels)
        self.encoder1 = _ConvBlock(1, channels)
        self.encoder2 = _ConvBlock(channels, channels * 2)
        self.encoder3 = _ConvBlock(channels * 2, channels * 4)
        self.bottleneck = _ConvBlock(channels * 4, channels * 8)
        self.pool = nn.MaxPool2d(2)
        self.up3 = nn.ConvTranspose2d(channels * 8, channels * 4, 2, stride=2)
        self.decoder3 = _ConvBlock(channels * 8, channels * 4)
        self.up2 = nn.ConvTranspose2d(channels * 4, channels * 2, 2, stride=2)
        self.decoder2 = _ConvBlock(channels * 4, channels * 2)
        self.up1 = nn.ConvTranspose2d(channels * 2, channels, 2, stride=2)
        self.decoder1 = _ConvBlock(channels * 2, channels)
        self.output = nn.Conv2d(channels, 1, 1)

    def forward(self, inputs):
        encoder1 = self.encoder1(inputs)
        encoder2 = self.encoder2(self.pool(encoder1))
        encoder3 = self.encoder3(self.pool(encoder2))
        bottleneck = self.bottleneck(self.pool(encoder3))
        decoder3 = self.decoder3(torch.cat((self.up3(bottleneck), encoder3), 1))
        decoder2 = self.decoder2(torch.cat((self.up2(decoder3), encoder2), 1))
        decoder1 = self.decoder1(torch.cat((self.up1(decoder2), encoder1), 1))
        return self.output(decoder1)


# Stores pupil ellipse, blink state, and confidence - data class

@dataclass(frozen=True)
class PupilObservation:
    ellipse: tuple | None
    blink: bool
    confidence: float


def _tile_positions(length, tile_size):
    last = length - tile_size
    step = max(1, 3 * tile_size // 4)
    return [*range(0, last, step), last]


def generate_probability_map(model, frame, roi, input_size, device):
    """Run overlapping model tiles on a fixed grid in camera-frame coordinates."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    height, width = gray.shape
    scaled_width = max(1, round(width * DETECTION_SCALE))
    scaled_height = max(1, round(height * DETECTION_SCALE))
    scaled = cv2.resize(gray, (scaled_width, scaled_height), interpolation=cv2.INTER_AREA)
    tile_width, tile_height = input_size
    pad_x = max(0, tile_width - scaled_width)
    pad_y = max(0, tile_height - scaled_height)
    scaled = cv2.copyMakeBorder(
        scaled, pad_y // 2, pad_y - pad_y // 2, pad_x // 2, pad_x - pad_x // 2,
        cv2.BORDER_REPLICATE,
    )

    x, y, roi_width, roi_height = roi
    # Include interpolation neighbors so the ROI cannot change predictions at its edge.
    left = x * scaled_width / width + pad_x // 2 - 1
    top = y * scaled_height / height + pad_y // 2 - 1
    right = (x + roi_width) * scaled_width / width + pad_x // 2 + 1
    bottom = (y + roi_height) * scaled_height / height + pad_y // 2 + 1
    positions = [
        (tx, ty)
        for ty in _tile_positions(scaled.shape[0], tile_height)
        for tx in _tile_positions(scaled.shape[1], tile_width)
        if tx < right and tx + tile_width > left and ty < bottom and ty + tile_height > top
    ]
    tiles = np.stack([
        scaled[ty:ty + tile_height, tx:tx + tile_width] for tx, ty in positions
    ])
    tensor = torch.from_numpy(tiles.astype(np.float32) / 255.0)[:, None].to(device)
    with torch.inference_mode():
        probabilities = torch.sigmoid(model(tensor))[:, 0].cpu().numpy()

    # Give predictions near the center of each tile more weight.
    weights_x = np.maximum(np.hanning(tile_width), 0.02)
    weights_y = np.maximum(np.hanning(tile_height), 0.02)
    weights = np.outer(weights_y, weights_x).astype(np.float32)
    total = np.zeros(scaled.shape, dtype=np.float32)
    coverage = np.zeros_like(total)
    for (tx, ty), probability in zip(positions, probabilities):
        region = np.s_[ty:ty + tile_height, tx:tx + tile_width]
        total[region] += probability * weights
        coverage[region] += weights
    np.divide(total, coverage, out=total, where=coverage > 0)
    unpadded = total[pad_y // 2:pad_y // 2 + scaled_height,
                     pad_x // 2:pad_x // 2 + scaled_width]
    full_probability = cv2.resize(unpadded, (width, height), interpolation=cv2.INTER_LINEAR)
    return full_probability[y:y + roi_height, x:x + roi_width]


# Converts probability map into binary pupil mask using confidence threshold - function

def create_pupil_mask(probability, threshold):
    return (probability >= float(threshold)).astype(np.uint8) * 255


# Finds pupil contours and removes contours outside expected pupil size - function

def select_pupil_contours(mask, minimum_area, maximum_area):
    contours, _ = cv2.findContours(
        mask,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE,
    )
    height, width = mask.shape
    candidates = []
    for contour in contours:
        if len(contour) < 5 or not minimum_area <= cv2.contourArea(contour) <= maximum_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        # A contour cut off by the crop cannot give a reliable pupil ellipse.
        if x > 0 and y > 0 and x + w < width and y + h < height:
            candidates.append(contour)
    return candidates


# Fits ellipse to selected pupil contour - function

def fit_pupil_ellipse(contour, roi_origin):
    (center_x, center_y), axes, angle = cv2.fitEllipse(contour)
    x, y = roi_origin
    local_ellipse = ((center_x, center_y), axes, angle)
    full_ellipse = ((center_x + x, center_y + y), axes, angle)
    return local_ellipse, full_ellipse


# Calculates pupil confidence using ML probability and contour/ellipse agreement - function

def calculate_pupil_confidence(probability, mask, contour, local_ellipse):
    contour_mask = np.zeros_like(mask)
    ellipse_mask = np.zeros_like(mask)
    cv2.drawContours(contour_mask, [contour], -1, 255, -1)
    cv2.ellipse(ellipse_mask, local_ellipse, 255, -1)
    contour_pixels = contour_mask > 0
    ellipse_pixels = ellipse_mask > 0
    union = np.count_nonzero(contour_pixels | ellipse_pixels)
    intersection = np.count_nonzero(contour_pixels & ellipse_pixels)
    agreement = intersection / union if union else 0.0
    mean_probability = (
        float(np.mean(probability[contour_pixels]))
        if np.any(contour_pixels)
        else 0.0
    )
    return float(np.clip(mean_probability * agreement, 0.0, 1.0))


class PupilDetector:
    def __init__(
        self,
        model,
        device,
        mask_threshold,
        input_size=(320, 192),
        min_area_px=MIN_PUPIL_AREA_PX,
        max_area_px=MAX_PUPIL_AREA_PX,
    ):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.input_size = tuple(int(value) for value in input_size)
        self.mask_threshold = float(mask_threshold)
        self.min_area_px = float(min_area_px)
        self.max_area_px = float(max_area_px)
        if not 0 < self.min_area_px <= self.max_area_px < float("inf"):
            raise ValueError("pupil area limits must be finite and positive")
        if len(self.input_size) != 2 or any(value <= 0 for value in self.input_size):
            raise ValueError("TinyUNet input dimensions must be positive")
        if not 0.0 <= self.mask_threshold <= 1.0:
            raise ValueError("mask threshold must be between zero and one")

    def warm_up(self):
        width, height = self.input_size
        example = torch.zeros((1, 1, height, width), device=self.device)
        with torch.inference_mode():
            self.model(example)

    # Organizes pupil detection operations and returns pupil observation - function

    def detect(self, frame, roi_rect):
        frame_height, frame_width = frame.shape[:2]
        x, y, width, height = (int(value) for value in roi_rect)
        if x < 0 or y < 0 or width <= 0 or height <= 0:
            raise ValueError("ROI must contain nonnegative x/y and positive size")
        if x + width > frame_width or y + height > frame_height:
            raise ValueError(
                f"ROI {roi_rect} does not fit frame {(frame_width, frame_height)}"
            )

        probability = generate_probability_map(
            self.model, frame, (x, y, width, height), self.input_size, self.device,
        )
        mask = create_pupil_mask(probability, self.mask_threshold)
        best = PupilObservation(None, True, 0.0)
        for contour in select_pupil_contours(mask, self.min_area_px, self.max_area_px):
            local_ellipse, full_ellipse = fit_pupil_ellipse(contour, (x, y))
            confidence = calculate_pupil_confidence(probability, mask, contour, local_ellipse)
            if confidence > best.confidence:
                best = PupilObservation(full_ellipse, False, confidence)
        return best


# Loads TinyUNet checkpoint and warms model before Frame Loop - function

def load_pupil_detector(checkpoint_path, device, mask_threshold):
    path = Path(checkpoint_path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"TinyUNet checkpoint not found: {path}")
    if device == "auto":
        selected_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    else:
        selected_device = torch.device(device)
    if selected_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    # Keeps restricted loading enabled while allowing stored PyTorch version metadata
    with torch.serialization.safe_globals([TorchVersion]):
        checkpoint = torch.load(
            path,
            map_location=selected_device,
            weights_only=True,
        )
    try:
        config = checkpoint["config"]
        state_dict = checkpoint["model_state_dict"]
        base_channels = int(config["base_channels"])
        input_size = (int(config["input_width"]), int(config["input_height"]))
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"TinyUNet checkpoint has invalid metadata: {error}") from error

    model = TinyUNet(base_channels=base_channels)
    model.load_state_dict(state_dict)
    detector = PupilDetector(
        model,
        selected_device,
        input_size=input_size,
        mask_threshold=mask_threshold,
    )
    detector.warm_up()
    return detector
