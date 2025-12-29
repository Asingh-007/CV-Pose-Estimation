import cv2 as cv
from cv2 import aruco
import matplotlib.pyplot as plt

def generate_aruco_marker(marker_id, marker_size=250, border_size=10, dictionary=aruco.DICT_6X6_250, plot=False, export_png=True):
    aruco_dict = aruco.getPredefinedDictionary(dictionary)
    marker_image = aruco.generateImageMarker(aruco_dict, marker_id, marker_size)
    marker_image = cv.copyMakeBorder(marker_image, border_size, border_size, border_size, border_size, cv.BORDER_CONSTANT, value=[255, 255, 255])
    if export_png:
        cv.imwrite(f'arduco_tags/aruco_marker_{marker_id}.png', marker_image)
    if plot:
        plt.figure(figsize=(6, 6))
        plt.axis('off')
        plt.imshow(marker_image, cmap='gray')
        plt.title(f'ArUco Marker ID: {marker_id}')
        plt.show()
    return marker_image

if __name__ == "__main__":
    marker_id = 42
    marker_image = generate_aruco_marker(marker_id, plot=True)
