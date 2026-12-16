"""Draft stereo rectification from checkerboard corners and matched scene points.

The cameras must remain fixed between frames. Matches should include well-spread,
non-coplanar scene points; repeated observations are not independent evidence.
Checkerboard images and matched images must use the same camera settings and
resolution. Intrinsics are estimated from the validated checkerboard corners.
The estimated translation is scaled by the supplied baseline, in millimetres.
Check the reported residuals and validate rectification on independent images
before using the resulting Q matrix for depth measurements.
"""

import argparse
import json
import os
import tempfile

import cv2
import numpy as np

from calibrate_from_validated_corners import StereoCalibrationFromValidatedCorners


def calibrate_intrinsics(report_path, image_dir):
    with open(report_path) as f:
        report = json.load(f)
    if not isinstance(report, dict):
        raise ValueError("Checkerboard report must be an object")
    size = report.get("checkerboard_size")
    if (
        not isinstance(size, list)
        or len(size) != 2
        or any(type(value) is not int or value < 2 for value in size)
    ):
        raise ValueError("Checkerboard report must contain a valid checkerboard_size")
    pairs = report.get("validated_pairs")
    if not isinstance(pairs, list) or len(pairs) < 3:
        raise ValueError("Need at least 3 validated checkerboard image pairs")

    image_size = None
    corner_count = size[0] * size[1]
    for pair in pairs:
        if not isinstance(pair, dict):
            raise ValueError("Each validated checkerboard pair must be an object")
        for file_key, corners_key in (
            ("left_file", "left_corners"),
            ("right_file", "right_corners"),
        ):
            filename = pair.get(file_key)
            if not isinstance(filename, str) or not filename:
                raise ValueError(f"Missing checkerboard {file_key}")
            path = os.path.join(image_dir, filename)
            image = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Could not read checkerboard image: {path}")
            height, width = image.shape[:2]
            if image_size is None:
                image_size = (width, height)
            elif image_size != (width, height):
                raise ValueError(f"Checkerboard image has inconsistent size: {path}")
            points = np.asarray(pair.get(corners_key), dtype=np.float32)
            if (
                points.shape not in ((corner_count, 1, 2), (corner_count, 2))
                or not np.isfinite(points).all()
            ):
                raise ValueError(f"Invalid {corners_key} for {path}")
            points = points.reshape(-1, 2)
            if (
                np.any(points[:, 0] < -0.5)
                or np.any(points[:, 0] > width - 0.5)
                or np.any(points[:, 1] < -0.5)
                or np.any(points[:, 1] > height - 0.5)
            ):
                raise ValueError(f"Checkerboard corners outside image bounds: {path}")

    if image_size is None:
        raise ValueError("No checkerboard images found in the report")

    # Intrinsics do not depend on the uniform physical scale of the board.
    calibrator = StereoCalibrationFromValidatedCorners(tuple(size), square_size_mm=1)
    objpoints, left_points, right_points, _ = calibrator.prepare_calibration_data(
        pairs, image_width=image_size[0], image_height=image_size[1]
    )
    rms_left, k_left, d_left, _, _ = cv2.calibrateCamera(
        objpoints, left_points, image_size, None, None
    )
    rms_right, k_right, d_right, _, _ = cv2.calibrateCamera(
        objpoints, right_points, image_size, None, None
    )
    matrices = {
        "K_left": k_left, "D_left": d_left,
        "K_right": k_right, "D_right": d_right,
    }
    for name in ("K_left", "K_right"):
        matrix = matrices[name]
        if (
            matrix.shape != (3, 3)
            or not np.isfinite(matrix).all()
            or matrix[0, 0] <= 0
            or matrix[1, 1] <= 0
        ):
            raise ValueError(f"Checkerboard calibration produced invalid {name}")
    for name in ("D_left", "D_right"):
        distortion = matrices[name]
        if (
            distortion.size not in (4, 5, 8, 12, 14)
            or not np.isfinite(distortion).all()
        ):
            raise ValueError(f"Checkerboard calibration produced invalid {name}")
        matrices[name] = distortion.reshape(1, -1)
    if not np.isfinite(rms_left) or not np.isfinite(rms_right):
        raise ValueError("Checkerboard calibration produced invalid RMS errors")
    return matrices, image_size, rms_left, rms_right


def load_matches(path, image_size):
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, dict) or not isinstance(data.get("pairs"), list):
        raise ValueError("Matches file must contain a 'pairs' list")

    left_points, right_points = [], []
    pending_count = 0
    for pair in data["pairs"]:
        if not isinstance(pair, dict):
            raise ValueError("Each image pair must be an object")
        pts1, pts2 = pair.get("pts1"), pair.get("pts2")
        if not isinstance(pts1, list) or not isinstance(pts2, list):
            raise ValueError("Each image pair must contain pts1 and pts2 lists")
        if len(pts1) != len(pts2):
            raise ValueError("Each image pair must have equal numbers of points")
        if pair.get("pending_pt1") is not None:
            pending_count += 1
        if not pts1:
            continue

        arrays = []
        for name, points in (("image1", pts1), ("image2", pts2)):
            image_path = pair.get(name)
            if not isinstance(image_path, str) or not image_path:
                raise ValueError(f"Missing {name} path")
            image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"Could not read {name}: {image_path}")
            height, width = image.shape[:2]
            if (width, height) != image_size:
                raise ValueError(
                    f"{image_path} has size {(width, height)}, "
                    f"but checkerboard images use {image_size}"
                )
            points_array = np.asarray(points, dtype=np.float64)
            if points_array.shape != (len(points), 2) or not np.isfinite(points_array).all():
                raise ValueError(f"Invalid points for {image_path}")
            if (
                np.any(points_array[:, 0] < -0.5)
                or np.any(points_array[:, 0] > width - 0.5)
                or np.any(points_array[:, 1] < -0.5)
                or np.any(points_array[:, 1] > height - 0.5)
            ):
                raise ValueError(f"Points outside image bounds: {image_path}")
            arrays.append(points_array)
        left_points.extend(arrays[0])
        right_points.extend(arrays[1])

    if len(left_points) < 8:
        raise ValueError(f"Need at least 8 complete matches; found {len(left_points)}")
    points1 = np.asarray(left_points, dtype=np.float64)
    points2 = np.asarray(right_points, dtype=np.float64)
    unique_count = len(np.unique(np.hstack((points1, points2)), axis=0))
    if unique_count < 8:
        raise ValueError(f"Need at least 8 distinct matches; found {unique_count}")
    for points in (points1, points2):
        if np.linalg.matrix_rank(points - points.mean(axis=0)) < 2:
            raise ValueError("Matched points must not all lie on a line")
    return points1, points2, pending_count


def estimate_calibration(points1, points2, matrices, image_size, baseline_mm, threshold_px):
    k1, d1 = matrices["K_left"], matrices["D_left"]
    k2, d2 = matrices["K_right"], matrices["D_right"]
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_MAX_ITER, 100, 1e-12)
    normalized = []
    for label, points, camera, distortion in (
        ("left", points1, k1, d1), ("right", points2, k2, d2)
    ):
        undistorted = cv2.undistortPointsIter(
            points.reshape(-1, 1, 2), camera, distortion, None, None, criteria
        ).reshape(-1, 2)
        if not np.isfinite(undistorted).all():
            raise ValueError(f"Undistorting {label} points produced invalid coordinates")
        rays = np.column_stack((undistorted, np.ones(len(undistorted))))
        projected, _ = cv2.projectPoints(
            rays, np.zeros(3), np.zeros(3), camera, distortion
        )
        round_trip = np.linalg.norm(projected.reshape(-1, 2) - points, axis=1)
        if not np.isfinite(round_trip).all() or round_trip.max() > 0.1:
            raise ValueError(
                f"Undistorting {label} points did not converge within 0.1 px "
                f"(maximum error: {round_trip.max():.3f} px)"
            )
        print(f"Maximum {label} undistortion round-trip error: {round_trip.max():.6f} px")
        normalized.append(undistorted)
    normalized1, normalized2 = normalized

    focal_length = np.mean([k1[0, 0], k1[1, 1], k2[0, 0], k2[1, 1]])
    essential, mask = cv2.findEssentialMat(
        normalized1, normalized2, np.eye(3), method=cv2.RANSAC,
        prob=0.999, threshold=threshold_px / focal_length,
    )
    if essential is None or essential.shape != (3, 3) or mask is None:
        raise ValueError("Could not estimate a unique essential matrix")
    ransac_inliers = int(np.count_nonzero(mask))
    if ransac_inliers < 8:
        raise ValueError(f"Only {ransac_inliers} RANSAC inliers; at least 8 are required")
    count, rotation, direction, pose_mask = cv2.recoverPose(
        essential, normalized1, normalized2, np.eye(3), mask=mask.copy()
    )
    if count < 8 or pose_mask is None:
        raise ValueError(f"Only {count} matches passed pose recovery; at least 8 are required")
    norm = np.linalg.norm(direction)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Pose recovery produced an invalid translation direction")
    translation = direction * (baseline_mm / norm)

    r1, r2, p1, p2, q, _, _ = cv2.stereoRectify(
        k1, d1, k2, d2, image_size, rotation, translation, alpha=-1
    )
    map_lx, map_ly = cv2.initUndistortRectifyMap(
        k1, d1, r1, p1, image_size, cv2.CV_32FC1
    )
    map_rx, map_ry = cv2.initUndistortRectifyMap(
        k2, d2, r2, p2, image_size, cv2.CV_32FC1
    )
    rect1 = cv2.perspectiveTransform(normalized1.reshape(-1, 1, 2), p1[:, :3] @ r1)
    rect2 = cv2.perspectiveTransform(normalized2.reshape(-1, 1, 2), p2[:, :3] @ r2)
    inliers = pose_mask.ravel() != 0
    # stereoRectify can produce either horizontal or vertical epipolar lines.
    disparity_axis = 0 if abs(p2[0, 3]) >= abs(p2[1, 3]) else 1
    perpendicular_axis = 1 - disparity_axis
    all_errors = (rect1 - rect2).reshape(-1, 2)[:, perpendicular_axis]
    errors = all_errors[inliers]
    if not all(
        np.isfinite(value).all()
        for value in (all_errors, q, map_lx, map_ly, map_rx, map_ry)
    ):
        raise ValueError("Rectification produced invalid values")
    print(
        "All matched points, perpendicular error: "
        f"median {np.median(np.abs(all_errors)):.3f} px; "
        f"90th percentile {np.percentile(np.abs(all_errors), 90):.3f} px"
    )
    width, height = image_size
    valid_left = (
        (map_lx >= 0) & (map_lx < width - 1)
        & (map_ly >= 0) & (map_ly < height - 1)
    )
    valid_right = (
        (map_rx >= 0) & (map_rx < width - 1)
        & (map_ry >= 0) & (map_ry < height - 1)
    )
    coverage = (
        float(valid_left.mean()),
        float(valid_right.mean()),
        float((valid_left & valid_right).mean()),
    )
    line_axis = 1 if disparity_axis == 0 else 0
    shared_lines = valid_left.any(axis=line_axis) & valid_right.any(axis=line_axis)
    print(
        f"Valid map coverage: left {coverage[0]:.1%}; "
        f"right {coverage[1]:.1%}; same-position {coverage[2]:.1%}; "
        f"shared epipolar lines {shared_lines.mean():.1%}"
    )
    if not shared_lines.any():
        raise ValueError(
            "Rectification maps have no shared valid epipolar lines; "
            "disparity matching is not possible"
        )
    result = {
        "stereoMapL_x": map_lx, "stereoMapL_y": map_ly,
        "stereoMapR_x": map_rx, "stereoMapR_y": map_ry,
        "Q": q, "R": rotation, "T": translation, **matrices,
    }
    return result, ransac_inliers, count, float(np.sqrt(np.mean(errors ** 2)))


def save_maps(path, matrices):
    path = os.path.abspath(path)
    if os.path.lexists(path):
        raise FileExistsError(f"Output already exists; choose a different path: {path}")
    directory = os.path.dirname(path)
    fd, temp_path = tempfile.mkstemp(dir=directory, suffix=".xml")
    os.close(fd)
    try:
        storage = cv2.FileStorage(temp_path, cv2.FILE_STORAGE_WRITE)
        if not storage.isOpened():
            raise OSError(f"Could not create XML file in {directory}")
        try:
            for name, matrix in matrices.items():
                storage.write(name, matrix)
        finally:
            storage.release()
        os.link(temp_path, path)
    finally:
        os.unlink(temp_path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", default="matches_by_frame.json")
    parser.add_argument(
        "--corners",
        default="camera_calibration/experiment_data/validated_corners_1/validation_report.json",
        help="Validated checkerboard corner report",
    )
    parser.add_argument(
        "--checkerboard-image-dir",
        default="camera_calibration/experiment_data/frames_pair",
        help="Directory containing images named in the checkerboard report",
    )
    parser.add_argument(
        "--baseline-mm", type=float, default=982.0,
        help="Physical camera baseline in millimetres (default: 982)",
    )
    parser.add_argument(
        "--ransac-threshold-px", type=float, default=2.0,
        help="Approximate RANSAC threshold in pixels (default: 2)",
    )
    parser.add_argument("--output", default="camera_calibration/stereoMap.xml")
    args = parser.parse_args()
    if not np.isfinite(args.baseline_mm) or args.baseline_mm <= 0:
        parser.error("--baseline-mm must be positive and finite")
    if not np.isfinite(args.ransac_threshold_px) or args.ransac_threshold_px <= 0:
        parser.error("--ransac-threshold-px must be positive and finite")

    matrices, image_size, rms_left, rms_right = calibrate_intrinsics(
        args.corners, args.checkerboard_image_dir
    )
    print(f"Checkerboard RMS: left {rms_left:.3f} px; right {rms_right:.3f} px")
    points1, points2, pending = load_matches(args.matches, image_size)
    result, ransac_count, pose_count, rms = estimate_calibration(
        points1, points2, matrices, image_size,
        args.baseline_mm, args.ransac_threshold_px,
    )
    result.update({
        "baseline_mm": args.baseline_mm,
        "ransac_threshold_px": args.ransac_threshold_px,
        "matches_file": args.matches,
        "checkerboard_report": args.corners,
        "checkerboard_rms_left": rms_left,
        "checkerboard_rms_right": rms_right,
        "ransac_inliers": ransac_count,
        "pose_inliers": pose_count,
        "rectified_inlier_rms_px": rms,
    })
    save_maps(args.output, result)
    print(f"Matches: {len(points1)}; RANSAC inliers: {ransac_count}; pose inliers: {pose_count}")
    print(f"Training inlier perpendicular RMS: {rms:.3f} px")
    if pending:
        print(f"Ignored incomplete points in {pending} image pairs")
    print(f"Baseline: {args.baseline_mm:g} mm; Q depth units: mm")
    print(f"Saved: {args.output}")
    print("Repeated observations of the same scene points are not independent.")
    print("Validate the rectification on independent images before using metric depth.")


if __name__ == "__main__":
    main()