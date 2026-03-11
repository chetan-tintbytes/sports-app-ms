import cv2
import numpy as np
from scipy.signal import savgol_filter
from .base import BaseVideoService

MAX_HUMAN_JUMP_METERS = 1.5


class VerticalLeapService(BaseVideoService):

    def _run_analysis(self, video_path, filename):
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            raise ValueError("Could not open video file. Ensure it is a valid video format.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0 or total_frames <= 0:
            cap.release()
            raise ValueError("Video file appears to be corrupt or has no readable frames.")

        bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=16, detectShadows=True
        )
        raw_detections = []  # (frame_index, y_pixel of head)

        for i in range(total_frames):
            ret, frame = cap.read()
            if not ret:
                break
            if i < fps / 2:
                bg_subtractor.apply(frame, learningRate=0.1)
                continue
            pos = self._detect_head_position(frame, bg_subtractor)
            if pos is not None:
                raw_detections.append((i, pos))

        cap.release()

        if len(raw_detections) < 15:
            raise ValueError(
                "Could not track the athlete for a sufficient duration. "
                "Ensure the video has a clear subject against a stable background."
            )

        frames, y_coords = zip(*raw_detections)

        # Baseline = the highest y value (lowest on screen = standing position)
        # In image coords, y increases downward, so max y = feet on ground
        baseline_y = max(y_coords)

        # Pixel span = max vertical rise detected
        pixel_span = abs(baseline_y - min(y_coords))
        if pixel_span == 0:
            raise ValueError(
                "No vertical movement detected. "
                "Ensure the athlete performs a jump within the video."
            )

        # Calibration: assume max detected rise equals MAX_HUMAN_JUMP_METERS
        # For accurate results the caller should provide a known reference height
        meters_per_pixel = MAX_HUMAN_JUMP_METERS / pixel_span

        full_frame_range = np.arange(frames[0], frames[-1] + 1)
        full_y = np.interp(full_frame_range, frames, y_coords)

        window = int(fps * 0.5)
        if window % 2 == 0:
            window += 1
        if window >= len(full_y):
            window = max(3, len(full_y) // 2 * 2 - 1)

        smooth_y = savgol_filter(full_y, window, polyorder=2)

        # Height above ground: invert y since image y increases downward
        height_px = baseline_y - smooth_y
        height_meters = height_px * meters_per_pixel
        height_meters = np.clip(height_meters, 0, MAX_HUMAN_JUMP_METERS)

        # Vertical velocity: derivative of height
        velocity_ms = np.gradient(height_meters) * fps

        leap_points = []
        for idx, frame_num in enumerate(full_frame_range):
            leap_points.append({
                "time_sec": round(float(frame_num / fps), 4),
                "height_m": round(float(height_meters[idx]), 4),
                "vertical_velocity_ms": round(float(velocity_ms[idx]), 4),
            })

        peak = max(leap_points, key=lambda p: p["height_m"])

        return {
            filename: {
                "peak_height_m": peak["height_m"],
                "peak_height_cm": round(peak["height_m"] * 100, 2),
                "peak_at_time_sec": peak["time_sec"],
                "data_points": leap_points,
            }
        }

    def _detect_head_position(self, frame, bg_subtractor, min_area=1000):
        fg_mask = bg_subtractor.apply(frame)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_CLOSE, kernel)
        fg_mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, kernel)

        contours, _ = cv2.findContours(fg_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        largest_contour = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest_contour) < min_area:
            return None

        x, y, w, h = cv2.boundingRect(largest_contour)
        # Track the top of the bounding box (head position)
        return y