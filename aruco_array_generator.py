import cv2 as cv
from cv2 import aruco
import matplotlib.pyplot as plt
from aruco_tag_generator import generate_aruco_marker
import random

def generate_aruco_array(marker_ids, rows, cols, marker_size=250, spacing=10, dictionary=aruco.DICT_6X6_250, plot=False, export_png=True):
    aruco_dict = aruco.getPredefinedDictionary(dictionary)
    array_image = aruco.generateImageMarker(aruco_dict, marker_ids[0], marker_size)
    for i in range(rows):
        row_image = None
        for j in range(cols):
            marker_id = marker_ids[i * cols + j]
            marker_image = generate_aruco_marker(marker_id, marker_size, border_size=spacing, dictionary=dictionary, plot=False, export_png=False)
            if row_image is None:
                row_image = marker_image
            else:
                row_image = cv.hconcat([row_image, marker_image])
        if i == 0:
            array_image = row_image
        else:
            array_image = cv.vconcat([array_image, row_image])
    if export_png:
        array_id = random.randint(0, 10000)
        cv.imwrite(f'aruco_tags/aruco_array_{array_id}.png', array_image)
    if plot:
        plt.figure(figsize=(8, 8))
        plt.axis('off')
        plt.imshow(array_image, cmap='gray')
        plt.title('ArdUco Marker Array')
        plt.show()
    return array_image

if __name__ == "__main__":
    marker_ids = [0, 1, 2, 3, 4, 5, 6, 7, 8]
    array_image = generate_aruco_array(marker_ids, rows=3, cols=3, spacing=20, plot=True)