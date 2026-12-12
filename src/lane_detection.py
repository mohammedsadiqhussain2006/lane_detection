import cv2
import numpy as np


def preprocess(frame):
    """Convert a BGR frame to a Canny edge image."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    return cv2.Canny(blur, 50, 150)


def region_of_interest(edges):
    """Keep edges inside a trapezoidal road region."""
    height, width = edges.shape
    mask = np.zeros_like(edges)

    polygon = np.array([[
        (0, height - 1),
        (int(width * 0.10), int(height * 0.95)),
        (int(width * 0.42), int(height * 0.58)),
        (int(width * 0.58), int(height * 0.58)),
        (int(width * 0.90), int(height * 0.95)),
        (width - 1, height - 1)
    ]], dtype=np.int32)

    cv2.fillPoly(mask, polygon, 255)
    return cv2.bitwise_and(edges, mask)


def detect_lines(masked_edges):
    """Detect line segments using the probabilistic Hough transform."""
    return cv2.HoughLinesP(
        masked_edges,
        rho=1,
        theta=np.pi / 180,
        threshold=40,
        minLineLength=30,
        maxLineGap=100
    )


def average_lane_lines(frame, lines):
    """Group Hough segments by slope and return averaged lane boundaries."""
    height, width = frame.shape[:2]
    left_lines = []
    right_lines = []

    if lines is None:
        return []

    for line in lines:
        x1, y1, x2, y2 = line

        dx = x2 - x1
        if dx == 0:
            continue

        slope = (y2 - y1) / dx

        # Ignore near-horizontal and unusually steep segments.
        if abs(slope) < 0.4 or abs(slope) > 2.5:
            continue

        intercept = y1 - slope * x1
        length = float(np.hypot(x2 - x1, y2 - y1))
        item = (slope, intercept, length)

        if slope < 0:
            left_lines.append(item)
        else:
            right_lines.append(item)

    lane_lines = []
    y_bottom = height - 1
    y_top = int(height * 0.60)

    for group in (left_lines, right_lines):
        if not group:
            continue

        slopes = np.array([item[0] for item in group], dtype=float)
        intercepts = np.array([item[1] for item in group], dtype=float)
        weights = np.array([item[2] for item in group], dtype=float)

        slope = np.average(slopes, weights=weights)
        intercept = np.average(intercepts, weights=weights)

        if abs(slope) < 0.001:
            continue

        x_bottom = int((y_bottom - intercept) / slope)
        x_top = int((y_top - intercept) / slope)

        # Clamp coordinates to the image.
        x_bottom = max(0, min(width - 1, x_bottom))
        x_top = max(0, min(width - 1, x_top))

        lane_lines.append((x_bottom, y_bottom, x_top, y_top))

    return lane_lines


def draw_lanes(frame, lane_lines):
    """Draw averaged lane boundaries over the original frame."""
    overlay = frame.copy()

    for x1, y1, x2, y2 in lane_lines:
        cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 8)

    return cv2.addWeighted(frame, 0.85, overlay, 1.0, 0)


def process_frame(frame):
    """Run the complete lane-detection pipeline on one BGR frame."""
    edges = preprocess(frame)
    roi = region_of_interest(edges)
    lines = detect_lines(roi)
    lane_lines = average_lane_lines(frame, lines)
    return draw_lanes(frame, lane_lines)
