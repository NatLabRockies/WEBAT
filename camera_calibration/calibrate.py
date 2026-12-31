"""
Stereo Camera Calibration
Make sure the corners are detected and validated before running this script.
"""

import cv2
import numpy as np
import os
import json


class StereoCalibrationFromValidatedCorners:
    """
    Calibrate stereo camera using the corner data
    """
    
    def __init__(self, checkerboard_size=(9, 6), square_size_mm=30):
        """
        Initialize calibrator
        
        Args:
            checkerboard_size: (width, height) of inner corners
            square_size_mm: Physical size of one square in mm
        """
        self.checkerboard_size = checkerboard_size
        self.square_size_mm = square_size_mm
        self.criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
        
        # Prepare object points
        self.objp = np.zeros((checkerboard_size[0] * checkerboard_size[1], 3), np.float32)
        self.objp[:, :2] = np.mgrid[0:checkerboard_size[0], 0:checkerboard_size[1]].T.reshape(-1, 2)
        self.objp *= square_size_mm
        
        self.objpoints = []
        self.imgpoints_left = []
        self.imgpoints_right = []
    
    def load_validated_corners(self, validation_file):
        """
        Load validated corners from JSON file
        
        Args:
            validation_file: Path to validation_report.json
            
        Returns:
            list: Validated corner pairs
        """
        print(f"\nLoading validated corners from: {validation_file}")
        
        with open(validation_file, 'r') as f:
            data = json.load(f)
        
        validated_pairs = data.get('validated_pairs', [])
        
        print(f"Loaded {len(validated_pairs)} validated pairs")
        
        return validated_pairs
    
    def prepare_calibration_data(self, validated_pairs, image_width=640, image_height=480):
        """
        Prepare calibration data from validated corners
        
        Args:
            validated_pairs: List of validated corner pairs
            image_width: Width of calibration images
            image_height: Height of calibration images
            
        Returns:
            tuple: (objpoints, imgpoints_left, imgpoints_right, img_shape)
        """
        objpoints = []
        imgpoints_left = []
        imgpoints_right = []
        
        for pair in validated_pairs:
            # Add object points
            objpoints.append(self.objp)
            
            # Convert corner lists to numpy arrays
            corners_left = np.array(pair['left_corners'], dtype=np.float32)
            corners_right = np.array(pair['right_corners'], dtype=np.float32)
            
            imgpoints_left.append(corners_left)
            imgpoints_right.append(corners_right)
        
        img_shape = (image_width, image_height)
        
        print(f"\nPrepared calibration data:")
        print(f"   Object points: {len(objpoints)}")
        print(f"   Left image points: {len(imgpoints_left)}")
        print(f"   Right image points: {len(imgpoints_right)}")
        print(f"   Image shape: {img_shape}")
        
        return objpoints, imgpoints_left, imgpoints_right, img_shape
    
    def calibrate(self, objpoints, imgpoints_left, imgpoints_right, img_shape,
                  constrain_intrinsics=False, initial_focal_px=1118.0):
        """
        Perform stereo calibration
        
        Args:
            objpoints: 3D world coordinates
            imgpoints_left: 2D image coordinates for left camera
            imgpoints_right: 2D image coordinates for right camera
            img_shape: (width, height) of images
            constrain_intrinsics: Fix the principal point at the image center,
                force fx = fy and estimate only k1 distortion. Use when the
                corners cover too little of the image to fit a full model.
            initial_focal_px: Starting focal length in pixels for the
                constrained fit (default: 19 mm lens / 0.017 mm pixel)
            
        Returns:
            dict: Calibration results
        """
        print(f"\nCalibrating stereo cameras...")
        
        camera_matrix, dist_coeffs, intrinsic_flags = None, None, 0
        if constrain_intrinsics:
            width, height = img_shape
            camera_matrix = np.array([[initial_focal_px, 0, (width - 1) / 2],
                                      [0, initial_focal_px, (height - 1) / 2],
                                      [0, 0, 1]], dtype=np.float64)
            dist_coeffs = np.zeros(5)
            intrinsic_flags = (cv2.CALIB_USE_INTRINSIC_GUESS
                               | cv2.CALIB_FIX_PRINCIPAL_POINT
                               | cv2.CALIB_FIX_ASPECT_RATIO
                               | cv2.CALIB_ZERO_TANGENT_DIST
                               | cv2.CALIB_FIX_K2
                               | cv2.CALIB_FIX_K3)
            print("   Intrinsic constraints: ON")
        
        # Calibrate individual cameras
        # OpenCV updates the initial guess in place, so each camera gets a copy
        print("   Calibrating left camera...")
        ret_left, mtx_left, dist_left, rvecs_left, tvecs_left = cv2.calibrateCamera(
            objpoints, imgpoints_left, img_shape,
            None if camera_matrix is None else camera_matrix.copy(),
            None if dist_coeffs is None else dist_coeffs.copy(),
            flags=intrinsic_flags
        )
        print(f"      RMS: {ret_left:.4f}")
        
        print("   Calibrating right camera...")
        ret_right, mtx_right, dist_right, rvecs_right, tvecs_right = cv2.calibrateCamera(
            objpoints, imgpoints_right, img_shape,
            None if camera_matrix is None else camera_matrix.copy(),
            None if dist_coeffs is None else dist_coeffs.copy(),
            flags=intrinsic_flags
        )
        print(f"      RMS: {ret_right:.4f}")
        
        # Stereo calibration
        print("   Performing stereo calibration...")
        flags = cv2.CALIB_FIX_INTRINSIC
        (ret_stereo, mtx_left, dist_left, mtx_right, dist_right, R, T, E, F,
         _, _, view_errors) = cv2.stereoCalibrateExtended(
            objpoints, imgpoints_left, imgpoints_right,
            mtx_left, dist_left, mtx_right, dist_right, img_shape,
            np.eye(3), np.zeros((3, 1)), criteria=self.criteria, flags=flags
        )
        print(f"      Stereo RMS: {ret_stereo:.4f}")
        
        # Stereo rectification
        print("   Computing stereo rectification...")
        R1, R2, P1, P2, Q, validRoi1, validRoi2 = cv2.stereoRectify(
            mtx_left, dist_left, mtx_right, dist_right, img_shape, R, T, alpha=-1
        )
        
        # Generate rectification maps
        print("   Generating rectification maps...")
        map1_left, map2_left = cv2.initUndistortRectifyMap(
            mtx_left, dist_left, R1, P1, img_shape, cv2.CV_32FC1
        )
        map1_right, map2_right = cv2.initUndistortRectifyMap(
            mtx_right, dist_right, R2, P2, img_shape, cv2.CV_32FC1
        )
        
        result = {
            'mtx_left': mtx_left,
            'dist_left': dist_left,
            'mtx_right': mtx_right,
            'dist_right': dist_right,
            'R': R,
            'T': T,
            'R1': R1,
            'R2': R2,
            'P1': P1,
            'P2': P2,
            'Q': Q,
            'map1_left': map1_left,
            'map2_left': map2_left,
            'map1_right': map1_right,
            'map2_right': map2_right,
            'img_shape': img_shape,
            'rms_left': ret_left,
            'rms_right': ret_right,
            'rms_error': ret_stereo,
            # One RMS value per pair, combining the left and right views
            'per_view_errors': np.sqrt(np.mean(view_errors ** 2, axis=1))
        }
        
        return result
    
    def calibrate_without_outliers(self, validated_pairs, image_width=640, image_height=480,
                                   outlier_factor=3.0, **calibrate_options):
        """
        Calibrate, drop pairs with a high stereo error and refit until none remain
        
        Args:
            validated_pairs: List of validated corner pairs (not modified)
            image_width: Width of calibration images
            image_height: Height of calibration images
            outlier_factor: Drop pairs whose stereo RMS error exceeds this many
                times the median pair error. None keeps every pair.
            **calibrate_options: Passed to calibrate()
            
        Returns:
            dict: Calibration results, including 'num_pairs' and 'excluded_pairs'
        """
        if outlier_factor is not None and outlier_factor <= 1:
            raise ValueError("outlier_factor must be greater than 1")
        
        kept = list(validated_pairs)
        excluded = []
        while True:
            data = self.prepare_calibration_data(kept, image_width, image_height)
            result = self.calibrate(*data, **calibrate_options)
            if outlier_factor is None:
                break
            
            errors = result['per_view_errors']
            limit = outlier_factor * np.median(errors)
            if not np.any(errors > limit):
                break
            
            excluded += [(pair['left_file'], float(error), float(limit))
                         for pair, error in zip(kept, errors) if error > limit]
            kept = [pair for pair, error in zip(kept, errors) if error <= limit]
            print(f"\nExcluded pairs above {limit:.2f} px; {len(kept)} pairs remain")
        
        result['num_pairs'] = len(kept)
        result['excluded_pairs'] = excluded
        return result
    
    def save_calibration_xml(self, calib_data, output_dir, filename='stereoMap_validated.xml'):
        """
        Save calibration to XML file with separate float32 x and y maps.
        
        Args:
            calib_data: Calibration results from calibrate()
            output_dir: Output directory
            filename: Output filename
        """
        os.makedirs(output_dir, exist_ok=True)
        output_file = os.path.join(output_dir, filename)
        
        cv_file = cv2.FileStorage(output_file, cv2.FILE_STORAGE_WRITE)
        
        cv_file.write('stereoMapL_x', calib_data['map1_left'])
        cv_file.write('stereoMapL_y', calib_data['map2_left'])
        cv_file.write('stereoMapR_x', calib_data['map1_right'])
        cv_file.write('stereoMapR_y', calib_data['map2_right'])
        cv_file.write('Q', calib_data['Q'])
        
        # Save camera matrices
        cv_file.write('K_left', calib_data['mtx_left'])
        cv_file.write('K_right', calib_data['mtx_right'])
        cv_file.write('D_left', calib_data['dist_left'])
        cv_file.write('D_right', calib_data['dist_right'])
        cv_file.write('R', calib_data['R'])
        cv_file.write('T', calib_data['T'])
        
        cv_file.release()
        
        print(f"\nSaved calibration to: {output_file}")
        print(f"   RMS Error: {calib_data['rms_error']:.4f}")
        print(f"   Image shape: {calib_data['img_shape']}")
    
    def save_calibration_report(self, calib_data, output_dir, filename='calibration_report.txt'):
        """
        Save detailed calibration report to text file
        
        Args:
            calib_data: Dictionary with calibration results
            output_dir: Directory to save report
            filename: Name of report file
        """
        output_file = os.path.join(output_dir, filename)
        
        with open(output_file, 'w') as f:
            f.write("="*70 + "\n")
            f.write("STEREO CAMERA CALIBRATION REPORT\n")
            f.write("="*70 + "\n\n")
            
            f.write("CALIBRATION RESULTS:\n")
            f.write("-"*70 + "\n")
            f.write(f"Left Camera RMS Error:        {calib_data['rms_left']:.4f} pixels\n")
            f.write(f"Right Camera RMS Error:       {calib_data['rms_right']:.4f} pixels\n")
            f.write(f"Stereo Calibration RMS Error: {calib_data['rms_error']:.4f} pixels\n")
            f.write(f"Image Resolution:             {calib_data['img_shape'][0]} x {calib_data['img_shape'][1]}\n\n")
            
            if 'excluded_pairs' in calib_data:
                f.write("PAIR SELECTION:\n")
                f.write("-"*70 + "\n")
                f.write(f"Pairs used:     {calib_data['num_pairs']}\n")
                f.write(f"Pairs excluded: {len(calib_data['excluded_pairs'])}\n")
                for name, error, limit in calib_data['excluded_pairs']:
                    f.write(f"  {name}: {error:.2f} px (limit {limit:.2f} px)\n")
                f.write("\n")
            
            f.write("INTERPRETATION:\n")
            f.write("-"*70 + "\n")
            if calib_data['rms_left'] < 0.5 and calib_data['rms_right'] < 0.5:
                f.write("Individual camera calibration: EXCELLENT (< 0.5)\n")
            elif calib_data['rms_left'] < 1.0 and calib_data['rms_right'] < 1.0:
                f.write("Individual camera calibration: GOOD (< 1.0)\n")
            else:
                f.write("Individual camera calibration: FAIR (> 1.0)\n")
            
            if calib_data['rms_error'] < 0.5:
                f.write("Stereo calibration: EXCELLENT (< 0.5)\n")
            elif calib_data['rms_error'] < 1.0:
                f.write("Stereo calibration: GOOD (< 1.0)\n")
            elif calib_data['rms_error'] < 2.0:
                f.write("Stereo calibration: FAIR (1.0-2.0)\n")
            else:
                f.write("Stereo calibration: POOR (> 2.0)\n")
                f.write("   → Recommendation: Review corner matching and recalibrate\n")
            f.write("   → RMS alone does not establish depth accuracy; validate with independent measurements.\n")
            
            f.write("\n")
            f.write("CAMERA INTRINSICS (Left):\n")
            f.write("-"*70 + "\n")
            f.write(f"Camera Matrix K_left:\n{calib_data['mtx_left']}\n\n")
            f.write(f"Distortion Coefficients D_left:\n{calib_data['dist_left']}\n\n")
            
            f.write("CAMERA INTRINSICS (Right):\n")
            f.write("-"*70 + "\n")
            f.write(f"Camera Matrix K_right:\n{calib_data['mtx_right']}\n\n")
            f.write(f"Distortion Coefficients D_right:\n{calib_data['dist_right']}\n\n")
            
            f.write("STEREO GEOMETRY:\n")
            f.write("-"*70 + "\n")
            f.write(f"Rotation Matrix R:\n{calib_data['R']}\n\n")
            f.write(f"Translation Vector T (mm):\n{calib_data['T']}\n\n")
            
            # Calculate baseline from T
            baseline_mm = np.linalg.norm(calib_data['T'])
            f.write(f"Baseline Distance: {baseline_mm:.2f} mm ({baseline_mm/10:.1f} cm)\n\n")
            
            f.write("DISPARITY-TO-DEPTH MATRIX Q:\n")
            f.write("-"*70 + "\n")
            f.write(f"Q Matrix:\n{calib_data['Q']}\n\n")
            
            f.write("="*70 + "\n")
            f.write("END OF REPORT\n")
            f.write("="*70 + "\n")
        
        with open(output_file, 'r') as f:
            print(f.read())
        print(f"\nSaved calibration report to: {output_file}")


def main():
    """
    Main calibration workflow using validated corners
    """
    print("\n" + "="*70)
    print("STEREO CALIBRATION FROM VALIDATED CORNERS")
    print("="*70)
    
    # Configuration
    VALIDATION_FILE = "experiment_data/validated_corners_auto_refined/validation_report.json"
    OUTPUT_DIR = "./"
    CHECKERBOARD_SIZE = (7, 7)
    SQUARE_SIZE_MM = 100
    IMAGE_WIDTH = 640
    IMAGE_HEIGHT = 480
    # True: fixed principal point, fx = fy, k1 only. False: OpenCV's default model
    CONSTRAIN_INTRINSICS = True
    SUFFIX = "constrained" if CONSTRAIN_INTRINSICS else "normal"
    # Drop pairs above this multiple of the median pair error (None: keep all)
    OUTLIER_FACTOR = 3.0
    
    # Initialize calibrator
    calibrator = StereoCalibrationFromValidatedCorners(
        checkerboard_size=CHECKERBOARD_SIZE,
        square_size_mm=SQUARE_SIZE_MM
    )
    
    # Load validated corners
    try:
        validated_pairs = calibrator.load_validated_corners(VALIDATION_FILE)
    except FileNotFoundError:
        print(f"Validation file not found: {VALIDATION_FILE}")
        print(f"Run corner detector first!")
        return
    
    if not validated_pairs:
        print("No validated pairs found!")
        return
    
    # Perform calibration, using the same camera model to find outlier pairs
    calib_data = calibrator.calibrate_without_outliers(
        validated_pairs,
        image_width=IMAGE_WIDTH,
        image_height=IMAGE_HEIGHT,
        outlier_factor=OUTLIER_FACTOR,
        constrain_intrinsics=CONSTRAIN_INTRINSICS
    )
    
    # Save results
    calibrator.save_calibration_xml(calib_data, OUTPUT_DIR, f'stereoMap_{SUFFIX}.xml')
    calibrator.save_calibration_report(calib_data, OUTPUT_DIR, f'calibration_report_{SUFFIX}.txt')
    
    print(f"\n{'='*70}")
    print("CALIBRATION COMPLETE")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
