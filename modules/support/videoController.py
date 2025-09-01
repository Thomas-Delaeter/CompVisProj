import logging

import cv2


class VideoController:
    def __init__(self, filepath, max_attempts=10, frame_divide=1):
        self.filename = filepath.split('/')[-1].split('.')[0]
        self.vidcap = cv2.VideoCapture(filepath)
        self.max_attempts = max_attempts
        self.total_frame_count = int(self.vidcap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.real_frame_rate = self.vidcap.get(cv2.CAP_PROP_FPS)
        self.frame_divide = frame_divide
        self.frame_rate = self.real_frame_rate / self.frame_divide
        self.current_frame_number = 0

    def __del__(self):
        self.vidcap.release()

    def start_at(self, frame_number):
        if frame_number < self.total_frame_count:
            self.current_frame_number = frame_number
            self.vidcap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)

    def get_next_frame(self, color=False):
        current_attempts = 0
        while current_attempts < self.max_attempts:
            successful_read, frame = self.vidcap.read()
            self.current_frame_number += 1
            if successful_read:
                if self.current_frame_number % self.frame_divide == 0:
                    if not color:
                        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                    return Frame(frame, self.current_frame_number)
            else:
                logging.warning(f"Failed to read frame at attempt {current_attempts}. Trying again...")
                current_attempts += 1

        logging.error(f"Failed to read frame after {self.max_attempts} attempts. Skipping...")
        return None

    def save_current_frame(self):
        frame = self.get_next_frame(color=True)
        if frame is not None:
            cv2.imwrite(f"{self.filename}_frame{self.get_frame_count()}.png", frame)

    def get_frame_count(self):
        return int(self.vidcap.get(cv2.CAP_PROP_POS_FRAMES))

    def get_real_frame_rate(self):
        return self.real_frame_rate

    def total_frames(self):
        return self.total_frame_count


class Frame:
    def __init__(self, frame, frame_number):
        self.framecalibrated = frame
        self.frame_number = frame_number
        self.frame_raw = frame

    def __call__(self):
        return self.framecalibrated

    def get_frame_raw(self):
        return self.frame_raw

    def calibrate(self, calibration_matrix, distortion_coeff):
        self.framecalibrated = cv2.undistort(self.frame_raw, calibration_matrix, distortion_coeff, None,
                                             calibration_matrix)

    def get_frame_number(self):
        return self.frame_number
