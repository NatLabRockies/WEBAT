"""Run python3 refine_thermal_corners.py once to create validated_corners_4.

Magenta numbers indicate weak image support, not independently measured
corners. Check quality.csv before calibration. Errors measure grid consistency
in pixels, not calibration accuracy. Offsets are relative to v3 in board cells.
"""

import csv
import json
import shutil
from pathlib import Path

import cv2
import numpy as np

from detect_thermal_corners import ROOT, SOURCE, SIZE, save_detection
from manual_corner_validator import ManualCornerValidator


PREVIOUS = ROOT / "validated_corners_3"
OUTPUT = ROOT / "validated_corners_4"
REVIEW = set(map(int, """
30771 30810 36796 36954 36979 37056 37088 37199 37228 37258 37426 37489
37541 37561 37651 37680 38013 51094 51657 51789 53347 64385 64409 64455
64540 64566 65779 65798 65938 66296 66549 66601 66991 67144 67181 67364
67407 67515 67693 67781 68002 68030 71266 71338 71363 71698 71742 72078
72346 72441 79248 79286 79354 80158 80195 80696 82257 82605 82809 82839
85323 85693 85871 94603 97007 99359 105350 105382 105416 105518 105535
105590 107531 107593 110142
""".split()))
GRID = np.indices(SIZE)[::-1].reshape(2, -1).T.astype(np.float64)


def frame(name):
    return int(Path(name).stem.split("_")[1])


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
    # Manual review: the mount obscures the top row, and v3 follows the
    # bottom outer edge. Moving up restores the Left view's checker polarity.
    if name == "middle_66296.png":
        offset = (0, -1)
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


def main():
    with (PREVIOUS / "detections.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    OUTPUT.mkdir()
    for subdir in ("detail", "overlay"):
        (OUTPUT / subdir).mkdir()
    quality = []
    corners = {}
    for row in rows:
        name = row["file"]
        if not row["corners_xy"]:
            shutil.copyfile(PREVIOUS / "overlay" / name, OUTPUT / "overlay" / name)
            continue
        image = cv2.imread(str(SOURCE / name))
        if image is None:
            raise OSError(f"Cannot read {name}")
        original = np.array(json.loads(row["corners_xy"]))
        adjusted, scores, offset = refine(image[:, :, 1], original, name)
        before = grid_errors(original)
        after = grid_errors(adjusted)
        # Do not replace a better-aligned grid just to change every frame.
        retained = adjusted is original
        if not ((adjusted >= 0) & (adjusted < image.shape[1::-1])).all():
            raise ValueError(f"Invalid corners in {name}")
        weak = (np.flatnonzero(scores < 0.65) + 1).tolist()
        quality.append([name, frame(name) in REVIEW, *offset, retained, *before, *after,
                        len(weak), " ".join(map(str, weak))])
        points = adjusted.reshape(49, 1, 2).astype(np.float32)
        row["corners_xy"] = json.dumps(points[:, 0].tolist())
        corners[name] = points.tolist()
        save_detection(image, SOURCE / name, points, OUTPUT, weak)

    with (OUTPUT / "quality.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file", "requested", "shift_col", "shift_row", "retained_v3",
                         "line_before_px", "spacing_before_px", "line_after_px",
                         "spacing_after_px", "weak_count", "weak_corner_ids"])
        writer.writerows(quality)
    with (OUTPUT / "detections.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (PREVIOUS / "validation_report.json").open() as stream:
        pairs = json.load(stream)["validated_pairs"]
    for pair in pairs:
        pair["left_corners"] = corners[pair["left_file"]]
        pair["right_corners"] = corners[pair["right_file"]]
        pair["validation"] = "auto-refined; see quality.csv"
    validator = ManualCornerValidator(SIZE)
    validator.save_validation_report(pairs, str(OUTPUT))
    validator.export_for_calibration(pairs, OUTPUT / "validated_corners.json")


if __name__ == "__main__":
    main()
