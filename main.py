import atexit
import queue
import signal
import threading
import time

import cv2
import numpy as np

from config import FRAME_DIVIDER
from modules.processing import Frame_processing
from modules.support import ResizeWithAspectRatio, VideoController
from modules.tree_detection import detect_trees, draw_overlay
from modules.calibration import calibration_analysis


class TreeMeasurement:
    def __init__(self, calibrationPath, videoPath):
        self.running = True
        self.framebyframe = False
        self.frame_queue = queue.Queue(maxsize=5)
        self.processed_queue = queue.Queue(maxsize=5)
        self.detection_queue = queue.Queue(maxsize=5)
        self.calibrationvideoController = VideoController(calibrationPath)
        self.videoController = VideoController(videoPath, frame_divide=FRAME_DIVIDER)
        self.calibration_matrix, self.distortion_coeff = calibration_analysis(self.calibrationvideoController)
        # self.calibration_matrix, self.distortion_coeff = np.array(
        #     [[1408.6, 0, 1327.3], [0, 1424.4, 809.41], [0, 0, 1]]), np.array(
        #     [[-0.28187, 0.15393, 0.00073897, 0.00042851, -0.060427]])
        self.ui_height = 720
        self.border_size = 20
        self.aspect_ratio = 16 / 9
        self.ui_width = int(self.ui_height * self.aspect_ratio)
        self.ui = np.zeros((self.ui_height + 2 * self.border_size, self.ui_width + 2 * self.border_size, 3),
                           dtype=np.uint8)

        self.frame_rate_real = self.videoController.get_real_frame_rate()
        self.frame_processing = Frame_processing(self.calibration_matrix, self.frame_rate_real)

        self.videoController.start_at(0)

    def pre_stage(self):

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        fps = self.frame_rate_real/FRAME_DIVIDER
        self.frame_size = (1280, 720)
        self.output_video = cv2.VideoWriter('Video Output.mp4', fourcc, fps, self.frame_size)
        return

    def frame_reader(self):
        while self.running:
            if not self.frame_queue.full():
                start_time = time.time()
                frame = self.videoController.get_next_frame(color=True)
                if frame is None:
                    self.running = False
                    break

                frame.calibrate(self.calibration_matrix, self.distortion_coeff)
                self.frame_queue.put(frame)

                print(
                    f"{frame.get_frame_number()} {frame.get_frame_number() / self.frame_rate_real:.1f}s | Frame read and calibrated in {time.time() - start_time:.2f} seconds.")
            else:
                time.sleep(0.1)

    def tree_detector(self):
        while self.running:
            if not self.frame_queue.empty() and not self.detection_queue.full():
                start_time = time.time()
                frame = self.frame_queue.get()
                outputs, tree_ROI = detect_trees(frame())
                self.detection_queue.put((frame, outputs, tree_ROI))
                print(
                    f"{frame.get_frame_number()} {frame.get_frame_number() / self.frame_rate_real:.1f}s | Trees detected in {time.time() - start_time:.2f} seconds.")
            else:
                time.sleep(0.1)

    def frame_processor(self):
        while self.running:
            if not self.detection_queue.empty() and not self.processed_queue.full():
                start_time = time.time()
                frame, outputs, tree_ROI = self.detection_queue.get()

                self.frame_processing.process_keypoints(frame, tree_ROI)

                processed_frame = draw_overlay(frame(), outputs)
                processed_frame = cv2.putText(processed_frame.copy(),
                                              f"Frame: {frame.get_frame_number()} time: {frame.get_frame_number() / self.frame_rate_real:.1f}s SPEED: {self.frame_processing.get_speed()}km/h",
                                              (30, frame().shape[0] - 100), cv2.FONT_HERSHEY_SIMPLEX, 2, (143, 0, 255),
                                              5, cv2.LINE_AA)

                if processed_frame.shape[1] != self.frame_size[0] or processed_frame.shape[0] != self.frame_size[1]:
                    processed_frame = cv2.resize(processed_frame, self.frame_size)

                self.output_video.write(processed_frame)

                self.processed_queue.put(processed_frame)
                print(
                    f"{frame.get_frame_number()} {frame.get_frame_number() / self.frame_rate_real:.1f}s | Frame processed in {time.time() - start_time:.2f} seconds.")
            else:
                time.sleep(0.1)

    def show_UI(self):
        if not self.processed_queue.empty():
            processed_frame = self.processed_queue.get()
            b = self.border_size
            resized_frame = ResizeWithAspectRatio(processed_frame, height=self.ui_height)
            self.ui[b:self.ui_height + b, b:self.ui_width + b] = resized_frame
            cv2.imshow("UI", self.ui)
        if self.framebyframe or cv2.waitKey(1) == ord("p"):
            self.framebyframe = True
            if cv2.waitKey() == ord("p"):
                self.framebyframe = False

    def run(self):
        self.pre_stage()
        reader_thread = threading.Thread(target=self.frame_reader)
        processor_thread = threading.Thread(target=self.frame_processor)
        detector_thread = threading.Thread(target=self.tree_detector)
        reader_thread.start()
        processor_thread.start()
        detector_thread.start()

        try:
            while self.running:
                self.show_UI()
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    self.running = False
                    break

        finally:
            reader_thread.join()
            processor_thread.join()
            detector_thread.join()
            cv2.destroyAllWindows()

    def cleanup(self):
        print("CLEANUP STARTED")
        self.__del__()

    def __del__(self):
        self.frame_processing.save_to_file()
        self.output_video.release()
        print("CLEANUP ENDED")


def signal_handler(signal, frame):
    treemeasurement.cleanup()


if __name__ == "__main__":
    treemeasurement = TreeMeasurement("source/calibration.MP4", "source/eastbound_20240319.MP4  ")
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    atexit.register(treemeasurement.cleanup)
    treemeasurement.run()
