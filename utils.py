"""
Shared utility functions for captcha gap detection.

Provides common image processing operations used across different detection
methods (contour-based, threshold-based, template matching).
"""

import cv2
import numpy as np
from copy import deepcopy


def show_img(img):
    """Display an image in a window. Press any key to close."""
    cv2.imshow('img', img)
    cv2.waitKey(0)
    cv2.destroyWindow('img')


def get_roi(img, init_y, ksize=136):
    """
    Extract the region of interest from the full captcha image.

    Crops the right half of the image at the given y offset, which is
    the area likely to contain the gap.

    :param img: full captcha image (BGR)
    :param init_y: y-coordinate where the gap piece starts
    :param ksize: height of the gap piece
    :return: (gray_roi, bgr_roi)
    """
    (h, w, c) = img.shape
    roi_img_rbg = img[init_y:init_y + ksize, int(w / 2):w]
    roi_img_gray = cv2.cvtColor(roi_img_rbg, cv2.COLOR_BGR2GRAY)
    return roi_img_gray, roi_img_rbg


def preprocess_roi(roi_img):
    """
    Preprocess a grayscale ROI for contour extraction.

    Applies binary thresholding, Canny edge detection, dilation, and
    erosion to produce clean edges suitable for findContours.

    :param roi_img: grayscale ROI image
    :return: preprocessed edge image
    """
    ret, threshold = cv2.threshold(
        src=roi_img, thresh=230, maxval=255, type=cv2.THRESH_BINARY
    )
    canny_img = cv2.Canny(threshold, 25, 75)
    kernal = np.ones((3, 3), dtype=np.uint8)
    dilation = cv2.dilate(src=canny_img, kernel=kernal, iterations=2)
    erod = cv2.erode(src=dilation, kernel=kernal, iterations=1)
    return erod


def alpha2white(img):
    """
    Convert transparent pixels in a 4-channel image to black.

    Pixels whose alpha channel is not 255 are set to [0, 0, 0, 0].

    :param img: BGRA image
    :return: modified image with transparent pixels zeroed out
    """
    sp = img.shape
    width = sp[0]
    height = sp[1]
    for yh in range(height):
        for xw in range(width):
            color_d = img[xw, yh]
            if color_d[3] != 255:
                img[xw, yh] = [0, 0, 0, 0]
    return img


def find_contours(proi_img, roi_img_rbg, area_range=(5000, 9000),
                  rect_area_range=(7000, 10000)):
    """
    Find contours matching the expected gap size and return their x positions.

    Filters contours by area and bounding-rectangle area, draws matches on
    a copy of the ROI for visualization, and collects x-coordinates.

    :param proi_img: preprocessed edge image
    :param roi_img_rbg: original BGR ROI (for drawing)
    :param area_range: (min, max) contour area to accept
    :param rect_area_range: (min, max) bounding rect area to accept
    :return: list of x-coordinates of detected gap candidates
    """
    contours, hierarchy = cv2.findContours(
        proi_img, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE
    )
    draw_img = deepcopy(roi_img_rbg)
    px_list = []

    area_min, area_max = area_range
    rect_min, rect_max = rect_area_range

    for i in range(len(contours)):
        area = cv2.contourArea(contours[i])
        if area_min < area < area_max:
            cv2.drawContours(draw_img, contours, i, (0, 0, 0), 1)
            x, y, w, h = cv2.boundingRect(contours[i])
            if rect_min <= (w * h) <= rect_max:
                cv2.rectangle(
                    draw_img, (x, y), (x + w, y + h),
                    color=(255, 0, 0), thickness=2
                )
                show_img(draw_img)
                draw_img = deepcopy(roi_img_rbg)
                px_list.append(x)
    return px_list


def get_px(px_list, captcha_width):
    """
    Average detected x positions and offset by half the captcha width.

    :param px_list: list of candidate x-coordinates
    :param captcha_width: full captcha image width
    :return: estimated gap x-coordinate, or -1 on failure
    """
    if not px_list:
        print('检测失败')
        return -1
    answer = sum(px_list) // len(px_list) + int(captcha_width / 2)
    print(answer)
    return answer


def match_template_and_draw(image, template, roi_img_rbg, width, height):
    """
    Run template matching on preprocessed images and draw results.

    Finds the best match location, draws a rectangle on the ROI, and
    displays the result.

    :param image: preprocessed full image (e.g. edge or binary)
    :param template: preprocessed template image
    :param roi_img_rbg: original BGR ROI for drawing rectangles
    :param width: template width
    :param height: template height
    :return: list of (x, y) top-left coordinates of matches
    """
    res = cv2.matchTemplate(
        image=image, templ=template, method=cv2.TM_CCOEFF_NORMED
    )
    print(np.max(res))
    loc = np.where(res == np.max(res))
    points = []
    for pt in zip(*loc[::-1]):
        cv2.rectangle(
            roi_img_rbg, pt, (pt[0] + width, pt[1] + height),
            color=(0, 0, 255), thickness=2
        )
        print(pt[0])
        points.append(pt)
    show_img(roi_img_rbg)
    return points
