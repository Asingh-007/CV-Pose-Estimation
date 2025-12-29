import cv2 as cv
import numpy as np
import glob

def calibrate_camera(calibration_images_path, chessboard_size=(9, 6), square_size=1.0, export_params=False):
    # Prepare object points based on the chessboard size and square size
    objp = np.zeros((chessboard_size[1]*chessboard_size[0], 3), np.float32)
    objp[:, :2] = np.mgrid[0:chessboard_size[0], 0:chessboard_size[1]].T.reshape(-1, 2) * square_size

    # Arrays to store object points and image points from all images
    objpoints = []  # 3d point in real world space
    imgpoints = []  # 2d points in image plane

    # Load calibration images
    images = glob.glob(calibration_images_path)

    for fname in images:
        img = cv.imread(fname)
        gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)

        # Find the chessboard corners
        ret, corners = cv.findChessboardCorners(gray, chessboard_size, None)

        # If found, add object points and image points
        if ret:
            objpoints.append(objp)
            imgpoints.append(corners)

            # Draw and display the corners
            cv.drawChessboardCorners(img, chessboard_size, corners, ret)
            cv.imshow('Chessboard Corners', img)
            cv.waitKey(500)

    cv.destroyAllWindows()

    # Calibrate the camera
    ret, mtx, dist, rvecs, tvecs = cv.calibrateCamera(objpoints, imgpoints, gray.shape[::-1], None, None)

    # Optionally export calibration parameters
    if export_params:
        np.savez('calibration_params.npz', mtx=mtx, dist=dist, rvecs=rvecs, tvecs=tvecs)

    return ret, mtx, dist, rvecs, tvecs

if __name__ == "__main__":
    # Example usage
    calibration_images_path = 'calibration_images/*.jpg'  # Path to your calibration images
    chessboard_size = (9, 6)  # Number of inner corners per chessboard row and column
    square_size = 0.025  # Size of a square in your defined unit (meters)

    ret, mtx, dist, rvecs, tvecs = calibrate_camera(calibration_images_path, chessboard_size, square_size, export_params=True)

    print("Calibration successful:", ret)
    print("Camera matrix:\n", mtx)
    print("Distortion coefficients:\n", dist)