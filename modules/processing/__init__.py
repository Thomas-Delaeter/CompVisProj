import cv2
import numpy as np
from pytesseract import pytesseract

from config import EPIPOLAR_MATCH_RATIO, MIN_SPEED, MAX_SPEED, SPEEDOMETER_FINDER_THRESHOLD, SIFT_FEATURES
from modules.processing.helper import line_intersection, visualize_frames, roi_matcher_helper
from modules.support import ResizeWithAspectRatio

FLANN_INDEX_KDTREE = 1
index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
search_params = dict(checks=50)


class Frame_processing:

    def __init__(self, calibration_matrix, frame_rate_real):
        self.calibration_matrix = calibration_matrix
        self.sift = cv2.SIFT_create(SIFT_FEATURES)
        self.flann = cv2.FlannBasedMatcher(index_params, search_params)

        self.frame_prev = None
        self.sift_prev = None
        self.frame_rate_real = frame_rate_real

        self.tree_ROI_prev = None
        self.camera_location = np.array([[0, 0, 0]])
        self.camera_location_timestamps = np.array([0])

        self.tree_locations = np.empty((0, 3))
        self.template = cv2.imread('./modules/processing/tofind2.png', 0)

        self.speed_idx = 0
        self.speed_buffer = np.zeros(3)
    def process_keypoints(self, frame, tree_ROI):
        if self.frame_prev is None:
            sift = self.sift.detectAndCompute(frame(), None)
            self.update_last_frame(frame, tree_ROI, sift)

            return

        self.check_speed(frame)

        if self.get_speed()  < MIN_SPEED:
            print("FAIL: speed not in range")
            return

        # Detect keypoints in both frames
        kp1, des1 = self.sift_prev
        kp2, des2 = self.sift.detectAndCompute(frame(), None)

        matches = self.flann.knnMatch(des1, des2, k=2)

        good_matches = [m for m, n in matches if m.distance < EPIPOLAR_MATCH_RATIO * n.distance]

        if len(good_matches) < 2:
            self.update_last_frame(frame, tree_ROI, (kp2, des2))
            print("FAIL: not enough matches")
            return

        pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        F, mask = cv2.findFundamentalMat(pts1, pts2, cv2.FM_LMEDS)
        if F is None or F.shape != (3, 3):
            print("FAIL: no fundamental matrix")
            return

        pts1 = pts1[mask.ravel() == 1]
        pts2 = pts2[mask.ravel() == 1]

        lines1 = cv2.computeCorrespondEpilines(pts2, 2, F)
        lines1 = lines1.reshape(-1, 3)
        lines2 = cv2.computeCorrespondEpilines(pts1, 1, F)
        lines2 = lines2.reshape(-1, 3)

        # visualize_frames(frame, self.frame_prev, lines1, pts1, lines2, pts2)

        if len(lines1) < 1 and len(lines2) < 1:
            return

        intersection1 = line_intersection(lines1[0], lines1[-1])
        intersection2 = line_intersection(lines2[0], lines2[-1])

        if not intersection2 or not intersection1:
            print("FAIL: no intersection")
            return

        # to percentage
        intersection1 = (intersection1[0] / self.frame_prev().shape[1], intersection1[1] / self.frame_prev().shape[0])
        intersection2 = (intersection2[0] / frame().shape[1], intersection2[1] / frame().shape[0])

        # if both between 0.4 and 0.6 set valid true
        if not 0.35 < intersection1[0] < 0.65 or not 0.35 < intersection1[1] < 0.65 or not 0.35 < intersection2[
            0] < 0.65 or not 0.35 < \
                             intersection2[1] < 0.65:
            print("FAIL: intersection not in range")
            print(intersection1, intersection2)
            # visualize_frames(frame, self.frame_prev, lines1, pts1, lines2, pts2)
            return

        # The frame is considered valid, so we continue

        number_of_frames = frame.get_frame_number() - self.frame_prev.get_frame_number()
        delta_t = number_of_frames / self.frame_rate_real
        displacement = self.get_speed() * 1000 / 3600 * delta_t

        essential_matrix, _ = cv2.findEssentialMat(pts2, pts1, self.calibration_matrix, method=cv2.RANSAC, prob=0.999,
                                                   threshold=1.0)
        _, rotation_matrix, translation_vector, _ = cv2.recoverPose(essential_matrix, pts2, pts1,
                                                                    self.calibration_matrix)

        translation_vector_scaled = translation_vector * displacement

        # something wrong?
        # Rt = np.hstack((rotation_matrix, translation_vector_scaled))
        # convert old camera to projective
        # camera_location_prev = np.append(self.camera_location[-1], 1)
        # new_camera_location = (Rt @ camera_location_prev.T).T
        new_camera_location = self.camera_location[-1] + (rotation_matrix @ translation_vector_scaled).T
        self.camera_location = np.vstack((self.camera_location, new_camera_location))
        self.camera_location_timestamps = np.append(self.camera_location_timestamps,
                                                    frame.get_frame_number() / self.frame_rate_real)

        print(f"ADDED LOCATION, NEW AMOUNT: {len(self.camera_location)}")

        tree_ROI_matched, tree_ROI_matched_prev = roi_matcher_helper(tree_ROI, self.tree_ROI_prev, frame().shape[1],
                                                                     self.frame_prev().copy())

        if len(tree_ROI_matched) == 0:
            self.update_last_frame(frame, tree_ROI, (kp2, des2))
            print("FAIL: no tree_ROI_matched")
            return

        K = self.calibration_matrix
        P1 = np.hstack((np.eye(3), np.zeros((3, 1))))  # Camera 1
        P2 = np.hstack((rotation_matrix, translation_vector_scaled))  # Camera 2 projected
        P1 = K @ P1
        P2 = K @ P2

        # flatten for processing
        tree_ROI_flattend = tree_ROI_matched.reshape(-1, 1, 2)
        tree_ROI_prev_flattend = tree_ROI_matched_prev.reshape(-1, 1, 2)

        points4D_homogeneous = cv2.triangulatePoints(P1, P2, tree_ROI_prev_flattend, tree_ROI_flattend)

        points3D = cv2.convertPointsFromHomogeneous(points4D_homogeneous.T)

        # mirror
        points3D = -points3D.reshape(-1, 3)
        points3D_absolute = points3D + self.camera_location[-1]

        if len(self.camera_location) % 100 == 0:
            # Saving every 100 camera points, so that we can visualize while it's still running
            self.save_to_file()

        self.tree_locations = np.vstack([self.tree_locations, points3D_absolute])
        self.update_last_frame(frame, tree_ROI, (kp2, des2))
        return

    def update_last_frame(self, frame, tree_ROI, sift):
        self.frame_prev = frame
        self.sift_prev = sift
        self.tree_ROI_prev = tree_ROI
        return

    def save_to_file(self):
        np.savetxt('camera_location.csv', self.camera_location, delimiter=',')
        np.savetxt('tree_locations.csv', self.tree_locations, delimiter=',')
        np.savetxt('camera_location_timestamps.csv', self.camera_location_timestamps, delimiter=',')
        return

    def check_speed(self, frame):
        pureblackwhiteframe = cv2.cvtColor(frame.get_frame_raw(), cv2.COLOR_BGR2GRAY)

        result = cv2.matchTemplate(pureblackwhiteframe, self.template, cv2.TM_CCOEFF_NORMED)
        loc = np.where(result >= SPEEDOMETER_FINDER_THRESHOLD)

        if loc[0].size > 0:
            pt = (loc[1][0], loc[0][0] + 20)
            test = pureblackwhiteframe[pt[1]:pt[1] + pureblackwhiteframe.shape[1], pt[0]:pt[0] + 220]

            _, test = cv2.threshold(test, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            test = cv2.GaussianBlur(test, (9, 9), 3)
            test = cv2.copyMakeBorder(test, 200, 200, 200, 200, cv2.BORDER_CONSTANT, value=0)
            test = ResizeWithAspectRatio(test, width=300)
            text = pytesseract.image_to_string(test, config="outputbase digits").replace('\n', '').replace(' ', '')

            if text.isdigit() and len(text) == 2 and int(text) < MAX_SPEED:
                print("NEW SPEED:", int(text))
                self.speed_buffer[self.speed_idx] = int(text)
                self.speed_idx = (self.speed_idx + 1) % 3

    def get_speed(self):
        return int(np.median(self.speed_buffer))
