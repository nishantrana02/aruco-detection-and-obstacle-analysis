import cv2
import numpy as np
import subprocess
import platform
import cv2.aruco as aruco

class Arena:
    def __init__(self, image_path):
        self.width = 1000
        self.height = 1000
        self.image_path = image_path
        self.detected_markers = []
        self.obstacles = 0
        self.total_area = 0.0

    def open_file(self, file_path):
        if platform.system() == 'Linux':
            subprocess.run(['xdg-open', file_path])
        elif platform.system() == 'Windows':
            os.startfile(file_path)
        elif platform.system() == 'Darwin':
            subprocess.run(['open', file_path])

    def identification(self):
        frame = cv2.imread(self.image_path)
        if frame is None:
            print(f"Error: Unable to load image from {self.image_path}")
            return

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        aruco_dict = aruco.getPredefinedDictionary(aruco.DICT_4X4_1000)
        parameters = aruco.DetectorParameters()
        corners, ids, _ = aruco.detectMarkers(gray, aruco_dict, parameters=parameters)

        if ids is not None:
            self.detected_markers = ids.flatten().tolist()
        else:
            print("No ArUco markers detected.")
            return

        if len(self.detected_markers) >= 4:
            sorted_indices = np.argsort(self.detected_markers)
            sorted_corners = [corners[i] for i in sorted_indices]

            source_points = np.array([
                sorted_corners[0][0][0],
                sorted_corners[1][0][1],
                sorted_corners[2][0][2],
                sorted_corners[3][0][3]
            ], dtype="float32")

            destination_points = np.array([
                [0, 0], [self.width - 1, 0],
                [self.width - 1, self.height - 1], [0, self.height - 1]
            ], dtype="float32")

            M = cv2.getPerspectiveTransform(source_points, destination_points)
            transformed = cv2.warpPerspective(frame, M, (self.width, self.height))
        else:
            print("At least 4 ArUco markers required.")
            return

        gray_transformed = cv2.cvtColor(transformed, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray_transformed, (3, 3), 0)
        filtered = cv2.bilateralFilter(blurred, 2, 256, 256)
        thresh = cv2.adaptiveThreshold(filtered, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                       cv2.THRESH_BINARY_INV, 9, 2)
        edges = cv2.Canny(thresh, 10, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for contour in contours:
            epsilon = 0.0045 * cv2.arcLength(contour, True)
            approx = cv2.approxPolyDP(contour, epsilon, True)
            area = cv2.contourArea(approx)
            if area > 1000:
                self.obstacles += 1
                self.total_area += area

    def text_file(self):
        path = "obstacles.txt"
        with open(path, "w") as f:
            f.write(f"Aruco ID: {self.detected_markers}\n")
            f.write(f"Obstacles: {self.obstacles}\n")
            f.write(f"Total area of obstacles: {self.total_area:.2f} pixels\n")
        self.open_file(path)

if __name__ == '__main__':
    arena = Arena('task1c_image.jpg')
    arena.identification()
    arena.text_file()
