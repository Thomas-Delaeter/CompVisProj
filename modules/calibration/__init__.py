import cv2
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from config import NUMBER_OF_CALIBRATION_FRAMES
from modules.support.videoController import VideoController

CALIBRATION_VIDEO = "../../source/calibration.MP4"


def calibration_analysis(video_controller, calibration_frames=NUMBER_OF_CALIBRATION_FRAMES):
    """
    Determines the intrinsic maxtrix of the camera and distortion parameters.

    aka fix the fisheye of the gopro
    :return:
    """
    # Manual estimation of the checkerboard by visual inspectation
    pattern_size = (6, 8)

    objpoints = []  # 3D points in real world space
    imgpoints = []  # 2D points in image plane

    objp = np.zeros((np.prod(pattern_size), 3), dtype=np.float32)
    objp[:, :2] = np.mgrid[0:pattern_size[0], 0:pattern_size[1]].T.reshape(-1, 2)

    # evenly select calibration_frames over the entire video
    indices = np.arange(0, video_controller.total_frames(), video_controller.total_frames() // calibration_frames)

    for index in tqdm(indices):
        video_controller.start_at(index)

        img_gray = video_controller.get_next_frame().frame_raw  # color is defaulted to gray
        retval, corners = cv2.findChessboardCorners(img_gray, pattern_size, None)

        if retval:
            objpoints.append(objp)
            imgpoints.append(corners)

    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(objpoints, imgpoints, img_gray.shape[::-1], None, None)

    return mtx, dist


if __name__ == "__main__":
    test_controller = VideoController(CALIBRATION_VIDEO)
    mtx, dist = calibration_analysis(test_controller)
    print(mtx, dist)

    test_controller.start_at(0)
    frame = test_controller.get_next_frame().frame_raw
    frame_undistorted = cv2.undistort(frame, mtx, dist, None, mtx)

    fig, axes = plt.subplots(1, 2)
    axes[0].imshow(frame)
    axes[0].axis("off")
    axes[1].imshow(frame_undistorted)
    axes[1].axis("off")
    plt.show()
