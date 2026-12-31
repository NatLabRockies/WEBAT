"""A semi-automated checkerboard corner detection and refinement pipeline for WEBAT Left/Middle frames.

Run python3 -m camera_calibration.detect_thermal_corners from the repository
root, then review the numbered crops and quality.csv before calibration.
A symmetric board does not guarantee that image-top-left identifies the same
physical corner.
"""

import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent / "experiment_data"
SOURCE = ROOT / "frames_pair"
OUTPUT = ROOT / "validated_corners_auto_refined"
SIZE = (7, 7)
GRID = np.indices(SIZE)[::-1].reshape(2, -1).T.astype(np.float64)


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
    raw_points = points
    quality = None
    weak = ()
    if points is not None:
        original = points.reshape(-1, 2).astype(np.float64)
        try:
            adjusted, scores, offset = refine(image[:, :, 1], original, path.name)
        except ValueError as exc:
            raise ValueError(f"Cannot refine {path.name}: {exc}") from exc
        if not ((adjusted >= 0) & (adjusted < image.shape[1::-1])).all():
            raise ValueError(f"Invalid corners in {path.name}")
        weak = (np.flatnonzero(scores < 0.65) + 1).tolist()
        quality = [path.name, *offset, adjusted is original,
                   *grid_errors(original), *grid_errors(adjusted),
                   len(weak), " ".join(map(str, weak))]
        points = adjusted.reshape(49, 1, 2).astype(np.float32)
    save_detection(image, path, points, OUTPUT, weak)
    return points, scale, raw_points, quality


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


def project(points, matrix):
    return cv2.perspectiveTransform(points[:, None], matrix)[:, 0]


def grid_errors(points):
    """RMS lateral line error and local spacing variation in original pixels."""
    grid = points.reshape(7, 7, 2)
    line, spacing = [], []
    for rows in (grid, grid.transpose(1, 0, 2)):
        centered = rows - rows.mean(axis=1, keepdims=True)
        line.extend(np.linalg.svd(centered, compute_uv=False)[:, 1] ** 2 / 7)
        steps = np.linalg.norm(np.diff(rows, axis=1), axis=2)
        spacing.extend(np.diff(steps, axis=1).ravel() ** 2)
    return np.sqrt([np.mean(line), np.mean(spacing)])


def refine(green, points, name):
    # Rectify only for the local search. Keep results in source pixel coordinates.
    h, _ = cv2.findHomography(GRID, points, cv2.LMEDS)
    pitch = 32
    warp = np.array([[pitch, 0, 2*pitch], [0, pitch, 2*pitch], [0, 0, 1.]])
    patch = cv2.warpPerspective(green, warp @ np.linalg.inv(h), (320, 320),
                                flags=cv2.INTER_CUBIC)
    axis = np.tanh(np.arange(-15, 16, dtype=np.float32) / 3)
    response = cv2.matchTemplate(patch.astype(np.float32), np.outer(axis, axis),
                                 cv2.TM_CCOEFF_NORMED)
    # A detector can lock onto a board edge and shift all seven rows by one.
    parity = (-1.) ** GRID.sum(axis=1)
    def support(offset):
        x, y = ((GRID.astype(int) + 2 + offset) * pitch - 15).T
        return abs(np.mean(response[y, x] * parity))

    offset = max(((dx, dy) for dx in (0, -1, 1) for dy in (0, -1, 1)), key=support)
    x, y = ((GRID.astype(int) + 2 + offset) * pitch - 15).T
    parity *= np.sign(np.median(response[y, x] * parity))
    offsets = []
    scores = []
    for i, j, sign in zip(x, y, parity):
        window = sign * response[j-8:j+9, i-8:i+9]
        v, u = np.unravel_index(window.argmax(), window.shape)
        scores.append(window[v, u])
        if min(u, v) == 0 or max(u, v) == 16:
            scores[-1] = 0
            offsets.append((0., 0.))
            continue
        # Quadratic interpolation around the local correlation maximum.
        shift = []
        for a, b, c in (window[v, u-1:u+2], window[v-1:v+2, u]):
            shift.append((c-a) / max(2*(2*b-a-c), 1e-6))
        offsets.append(np.array([u-8, v-8]) + shift)
    scores = np.array(scores)
    measured = project(GRID + offset + np.array(offsets) / pitch, h)
    reliable = scores >= 0.65
    if reliable.sum() < 25:
        raise ValueError(f"Insufficient image support: {reliable.sum()}/49")
    fit, _ = cv2.findHomography(GRID[reliable], measured[reliable], cv2.LMEDS)
    model = project(GRID, fit)
    # Keep local departures (including lens distortion); downweight weak junctions.
    residual = measured - model
    step = np.median(np.linalg.norm(model[7:] - model[:-7], axis=1))
    weight = np.clip((scores - 0.65) / 0.25, 0, 1)
    weight /= 1 + (np.linalg.norm(residual, axis=1) / (0.075 * step)) ** 2
    before = grid_errors(points)
    for strength in (1., .85, .7, .55):
        adjusted = model + strength * weight[:, None] * residual
        if np.all(grid_errors(adjusted) <= before):
            return adjusted, scores, offset
    if any(offset):
        raise ValueError(f"Review shifted grid in {name} before export")
    return points, scores, offset


def save_results(pairs, source, output):
    corners_dir = output / "corners_pair"
    corners_dir.mkdir()
    for pair in pairs:
        images = []
        for side in ("left", "right"):
            path = source / pair[f"{side}_file"]
            image = cv2.imread(str(path))
            if image is None:
                raise OSError(f"Cannot read {path}")
            images.append(image)

        left = np.asarray(pair["left_corners"], dtype=np.float32).reshape(-1, 2)
        right = np.asarray(pair["right_corners"], dtype=np.float32).reshape(-1, 2)
        if len(left) != len(right):
            raise ValueError(f"Unequal corner counts for pair {pair['pair_num']}")
        for i, (left_corner, right_corner) in enumerate(zip(left, right)):
            progress = i / max(1, len(left) - 1)
            if progress < 0.5:
                color = (int(255 * (1 - 2 * progress)), int(510 * progress), 0)
            else:
                color = (0, int(255 * (1 - 2 * (progress - 0.5))),
                         int(510 * (progress - 0.5)))
            for image, corner in zip(images, (left_corner, right_corner)):
                cv2.circle(image, tuple(map(int, corner)), 3, color, -1)
        name = f"pair_{pair['pair_num']:03d}_{pair['left_file']}"
        save(corners_dir / name, np.hstack(images))

    report = {"checkerboard_size": SIZE, "total_pairs": len(pairs),
              "validated_pairs": pairs}
    with (output / "validation_report.json").open("w") as stream:
        json.dump(report, stream, indent=2)
    with (output / "validation_summary.txt").open("w") as stream:
        stream.write("CORNER VALIDATION SUMMARY\n" + "=" * 60 + "\n\n")
        stream.write(f"Checkerboard Size: {SIZE}\nTotal Pairs Validated: {len(pairs)}\n\n")
        stream.write("Valid Pairs:\n")
        for pair in pairs:
            stream.write(f"  - Pair {pair['pair_num']}: {pair['left_file']}\n")
    calibration_ready = {
        "checkerboard_size": SIZE,
        "num_pairs": len(pairs),
        "pairs": [{key: pair[key] for key in ("pair_num", "left_corners", "right_corners")}
                  for pair in pairs],
    }
    with (output / "validated_corners.json").open("w") as stream:
        json.dump(calibration_ready, stream)


def main():
    left = sorted(SOURCE.glob("left_*.png"))
    middle = [p.with_name(p.name.replace("left_", "middle_")) for p in left]
    if not left or set(middle) != set(SOURCE.glob("middle_*.png")):
        raise ValueError("Expected matching Left/Middle frame IDs")
    if OUTPUT.exists():
        raise FileExistsError(f"Output already exists; choose a new output directory: {OUTPUT}")
    OUTPUT.mkdir()
    for folder in ("overlay", "detail"):
        (OUTPUT / folder).mkdir()
    cv2.setNumThreads(1)
    pairs = []
    with ThreadPoolExecutor(max_workers=6) as pool, \
         (OUTPUT / "detections.csv").open("w", newline="") as stream, \
         (OUTPUT / "quality.csv").open("w", newline="") as quality_stream:
        writer = csv.writer(stream)
        quality_writer = csv.writer(quality_stream)
        writer.writerow(["pair_num", "file", "detected", "scale", "corners_xy",
                         "raw_corners_xy"])
        quality_writer.writerow(["file", "shift_col", "shift_row", "retained_detection",
                                 "line_before_px", "spacing_before_px", "line_after_px",
                                 "spacing_after_px", "weak_count", "weak_corner_ids"])
        results = pool.map(process, (p for group in zip(left, middle) for p in group))
        for i, (lpath, mpath) in enumerate(zip(left, middle), 1):
            corners = []
            for path in (lpath, mpath):
                points, scale, raw_points, quality = next(results)
                writer.writerow([i, path.name, points is not None, scale,
                                 json.dumps(points[:, 0].tolist()) if points is not None else "",
                                 json.dumps(raw_points[:, 0].tolist()) if raw_points is not None else ""])
                if quality is not None:
                    quality_writer.writerow(quality)
                if points is not None:
                    corners.append(points.tolist())
            if len(corners) == 2:
                pairs.append(dict(pair_num=i, left_file=lpath.name, right_file=mpath.name,
                                  left_corners=corners[0], right_corners=corners[1],
                                  validation="auto-refined; see quality.csv"))
            if i % 100 == 0:
                print(f"{i}/{len(left)} processed, {len(pairs)} complete", flush=True)
    save_results(pairs, SOURCE, OUTPUT)

    print(f"Automatic refinement complete: {OUTPUT}")
    print("Review corner correspondence and quality.csv before calibration.")


if __name__ == "__main__":
    main()
