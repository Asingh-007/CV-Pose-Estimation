import cv2 as cv
from cv2 import aruco
import numpy as np

def estimate_aruco_pose(image, marker_length=0.05, aruco_dict_type=aruco.DICT_6X6_250, calibration_params_path=None):
    # Load camera calibration parameters if provided
    if calibration_params_path:
        with np.load(calibration_params_path) as X:
            mtx, dist = X['mtx'], X['dist']
    else:
        mtx, dist = None, None

    # Convert image to grayscale
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)

    # Define the ArUco dictionary and parameters
    aruco_dict = aruco.getPredefinedDictionary(aruco_dict_type)
    parameters = aruco.DetectorParameters()

    # Detect markers in the image
    corners, ids, rejectedImgPoints = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

    # If markers are detected
    if ids is not None:
        # Estimate pose of each marker
        rvecs, tvecs, _ = aruco.estimatePoseSingleMarkers(corners, marker_length, mtx, dist)

        # Draw detected markers and their axes
        aruco.drawDetectedMarkers(image, corners, ids)
        for i in range(len(ids)):
            cv.drawFrameAxes(image, mtx, dist, rvecs[i], tvecs[i], marker_length / 2)

        return ids, rvecs, tvecs, image
    else:
        return None, None, None, image

if __name__ == "__main__":
    # Example usage
    input_image_path = 'aruco_tags\\aruco_array_191.png'
    calibration_params_path = 'calibration_params.npz'  # Path to your calibration parameters

    image = cv.imread(input_image_path)
    ids, rvecs, tvecs, output_image = estimate_aruco_pose(image, calibration_params_path=calibration_params_path)

    cv.imshow('Aruco Pose Estimation', output_image)
    cv.waitKey(0)
    cv.destroyAllWindows()