import cv2
import numpy as np
from matplotlib import pyplot as plt


def draw_lines(img, lines, pts):
    r, c, _ = img.shape
    for idx, (r, pt) in enumerate(zip(lines, pts)):
        color = tuple(np.random.randint(0, 255, 3).tolist())
        x0, y0 = map(int, [0, -r[2] / r[1]])
        x1, y1 = map(int, [c, -(r[2] + r[0] * c) / r[1]])
        img = cv2.line(img, (x0, y0), (x1, y1), color, 1)
        img = cv2.circle(img, tuple(np.int32(pt[0])), 1, color, -1)
    return img


def line_intersection(line1, line2):
    x, y, z = np.cross(line1, line2)
    if z == 0:
        return None
    return (x / z, y / z)


def visualize_frames(frame, frame_prev, lines1, pts1, lines2, pts2):
    frame_prev_with_lines = draw_lines(frame_prev().copy(), lines1, pts1)
    frame_with_lines = draw_lines(frame().copy(), lines2, pts2)

    fig, ax = plt.subplots(1, 2, figsize=(15, 10))
    ax[0].imshow(cv2.cvtColor(frame_prev_with_lines, cv2.COLOR_BGR2RGB))
    ax[0].set_title(f'frame_prev_with_lines: {frame_prev.get_frame_number()} with Epipolar Lines')
    ax[0].axis('off')
    ax[1].imshow(cv2.cvtColor(frame_with_lines, cv2.COLOR_BGR2RGB))
    ax[1].set_title(f'frame_with_lines {frame.get_frame_number()} with Epipolar Lines')
    ax[1].axis('off')

    plt.show()


def calculate_distance_and_angle(point1, point2):
    point1 = np.array(point1)
    point2 = np.array(point2)
    distance = np.linalg.norm(point2 - point1)
    angle_rad = np.arctan2(point2[1] - point1[1], point2[0] - point1[0])
    angle_deg = np.degrees(angle_rad)
    return distance, angle_deg


def roi_matcher_helper(tree_ROI, tree_ROI_prev, width, frame_prev):
    matched_ROI = []
    matched_ROI_prev = []

    unmatched_tree_ROI = tree_ROI.copy()

    for tree_prev in tree_ROI_prev:
        lp_prev = tree_prev[1]
        for i, tree in enumerate(unmatched_tree_ROI):
            lp = tree[1]
            distance, angle = calculate_distance_and_angle(lp_prev, lp)

            # temp = frame_prev.copy()
            # cv2.arrowedLine(temp, (int(cp_prev[0]), int(cp_prev[1])), (int(cp[0]), int(cp[1])), (0, 255, 0), 3)
            # cv2.imshow("frame_prev", temp)
            # print("output", distance, angle)
            # cv2.waitKey()

            if (lp_prev[0] < width / 2 and distance < 150 and 180 > angle > 90) or (
                    lp_prev[0] > width / 2 and distance < 150 and 90 > angle > 0):
                matched_ROI_prev.append(tree_prev[1:3])
                matched_ROI.append(tree[1:3])

                unmatched_tree_ROI = np.delete(unmatched_tree_ROI, i, 0)
                break

    return np.array(matched_ROI), np.array(matched_ROI_prev)


def calculate_width(tree_set):
    width_set = []
    for tree in tree_set:
        distance = np.linalg.norm(np.array(tree[0]) - np.array(tree[1]))
        width_set.append(distance)
    return np.array(width_set)


def calculate_median_set(trees):
    median_set = []
    for tree in trees:
        # Extract the first and second coordinates from each pair
        coordinates_0 = np.array([pair[0] for pair in tree])
        coordinates_1 = np.array([pair[1] for pair in tree])

        # Calculate the median for each dimension separately
        median_coord_0 = np.median(coordinates_0, axis=0)
        median_coord_1 = np.median(coordinates_1, axis=0)

        # Append the median pair
        median_set.append([median_coord_0, median_coord_1])
    return np.array(median_set)
