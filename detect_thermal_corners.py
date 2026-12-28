"""Run python3 detect_thermal_corners.py for WEBAT Left/Middle auto-detections.

Review the numbered crops before calibration: a symmetric board does not
guarantee that image-top-left identifies the same physical corner.
"""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from manual_corner_validator import ManualCornerValidator


ROOT = Path(__file__).resolve().parent / "camera_calibration" / "experiment_data"
SOURCE = ROOT / "frames_pair"
OUTPUT = ROOT / "validated_corners_3"
SIZE = (7, 7)


def detect(image, left):
    # Exclude the lower reflection and search at higher resolution for small boards.
    x = 160 if left else 0
    regions = [(x, 55, 480, 345), (240, 165, 400, 300) if left else (0, 100, 430, 240)]
    if left:
        regions.append((350, 260, 180, 155))
    for x, y, width, height, scale in [(*region, s) for region in regions for s in (1, 2)]:
        green = image[y:y + height, x:x + width, 1]
        roi = cv2.resize(green, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        found, points = cv2.findChessboardCornersSB(
            roi, SIZE, flags=cv2.CALIB_CB_ACCURACY | cv2.CALIB_CB_EXHAUSTIVE
        )
        if not found:
            continue
        grid = (points.reshape(7, 7, 2) + 0.5) / scale - 0.5
        grid += (x, y)
        horizontal = grid[:, -1].mean(0) - grid[:, 0].mean(0)
        if abs(horizontal[0]) < abs(horizontal[1]):
            grid = grid.transpose(1, 0, 2)
        if grid[0, :, 1].mean() > grid[-1, :, 1].mean():
            grid = grid[::-1]
        if grid[:, 0, 0].mean() > grid[:, -1, 0].mean():
            grid = grid[:, ::-1]
        return grid.reshape(49, 1, 2), scale
    return None, 0


def save(path, image):
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Cannot write {path}")


def process(path):
    image = cv2.imread(str(path))
    if image is None or image.shape[:2] != (480, 640):
        raise ValueError(f"Unreadable or unexpected frame size: {path}")
    points, scale = detect(image, path.name.startswith("left_"))
    save_detection(image, path, points, OUTPUT)
    return points, scale


def save_detection(image, path, points, output, weak=()):
    if points is not None:
        x, y, w, h = cv2.boundingRect(points)
        side = max(w, h) * 1.45
        ratio = 720 / side
        transform = np.array([[ratio, 0, 360 - ratio * (x + w / 2)],
                              [0, ratio, 360 - ratio * (y + h / 2)]])
        crop = cv2.warpAffine(image, transform, (720, 720), flags=cv2.INTER_CUBIC)
        zoomed = cv2.transform(points, transform)
        for i, (point, zoom) in enumerate(zip(points[:, 0], zoomed[:, 0]), 1):
            a = tuple(np.rint(point).astype(int))
            b = tuple(np.rint(zoom).astype(int))
            color = (0, 255, 60) if i == 1 else (255, 255, 0)
            if i in weak:
                color = (255, 0, 255)
            for ink, thickness in [((0, 0, 0), 3), (color, 1)]:
                cv2.drawMarker(image, a, ink, cv2.MARKER_CROSS, 5, thickness, cv2.LINE_AA)
                cv2.drawMarker(crop, b, ink, cv2.MARKER_CROSS, 15, thickness, cv2.LINE_AA)
                cv2.putText(crop, str(i), (b[0]+7, b[1]-8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.5, ink, thickness, cv2.LINE_AA)
        save(output / "detail" / path.name, crop)
    else:
        cv2.putText(image, "Not detected", (12, 45), cv2.FONT_HERSHEY_SIMPLEX,
                    0.8, (0, 0, 255), 2, cv2.LINE_AA)
    save(output / "overlay" / path.name, image)


def main():
    left = sorted(SOURCE.glob("left_*.png"))
    middle = [p.with_name(p.name.replace("left_", "middle_")) for p in left]
    if not left or set(middle) != set(SOURCE.glob("middle_*.png")):
        raise ValueError("Expected matching Left/Middle frame IDs")
    OUTPUT.mkdir()
    for folder in ("overlay", "detail"):
        (OUTPUT / folder).mkdir()
    cv2.setNumThreads(1)
    pairs = []
    with ThreadPoolExecutor(max_workers=6) as pool, (OUTPUT / "detections.csv").open(
        "w", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["pair_num", "file", "detected", "scale", "corners_xy"])
        results = pool.map(process, (p for group in zip(left, middle) for p in group))
        for i, (lpath, mpath) in enumerate(zip(left, middle), 1):
            corners = []
            for path in (lpath, mpath):
                points, scale = next(results)
                writer.writerow([i, path.name, points is not None, scale,
                                 json.dumps(points[:, 0].tolist()) if points is not None else ""])
                if points is not None:
                    corners.append(points.tolist())
            if len(corners) == 2:
                pairs.append(dict(pair_num=i, left_file=lpath.name, right_file=mpath.name,
                                  left_corners=corners[0], right_corners=corners[1],
                                  validation="auto-detected"))
            if i % 100 == 0:
                print(f"{i}/{len(left)} processed, {len(pairs)} complete", flush=True)
    validator = ManualCornerValidator(SIZE)
    validator.save_validation_report(pairs, str(OUTPUT))
    validator.export_for_calibration(pairs, OUTPUT / "validated_corners.json")


if __name__ == "__main__":
    main()
