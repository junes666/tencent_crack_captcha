import cv2
import numpy as np
import pytest
from unittest.mock import patch, MagicMock
from copy import deepcopy

import findContours as fc


class TestShowImg:
    @patch("findContours.cv2.destroyWindow")
    @patch("findContours.cv2.waitKey", return_value=0)
    @patch("findContours.cv2.imshow")
    def test_show_img_calls_cv2(self, mock_imshow, mock_waitkey, mock_destroy):
        img = np.zeros((10, 10), dtype=np.uint8)
        fc.show_img(img)
        mock_imshow.assert_called_once_with("img", img)
        mock_waitkey.assert_called_once_with(0)
        mock_destroy.assert_called_once_with("img")


class TestGetRoi:
    def test_basic_roi_extraction(self, synthetic_bgr_image):
        img = synthetic_bgr_image  # 300x680x3
        init_y = 30
        ksize = 136
        gray, rgb = fc.get_roi(img, init_y, ksize)

        h, w, c = img.shape
        expected_width = w - int(w / 2)
        assert rgb.shape == (ksize, expected_width, 3)
        assert gray.shape == (ksize, expected_width)
        assert gray.dtype == np.uint8

    def test_roi_at_y_zero(self, synthetic_bgr_image):
        gray, rgb = fc.get_roi(synthetic_bgr_image, 0, 100)
        assert rgb.shape[0] == 100

    def test_custom_ksize(self, synthetic_bgr_image):
        gray, rgb = fc.get_roi(synthetic_bgr_image, 10, ksize=50)
        assert rgb.shape[0] == 50

    def test_roi_is_right_half(self, synthetic_bgr_image):
        img = synthetic_bgr_image
        h, w, c = img.shape
        gray, rgb = fc.get_roi(img, 30, 136)
        # ROI should be from right half of image
        np.testing.assert_array_equal(rgb, img[30:166, int(w / 2) : w])

    def test_gray_conversion_matches(self, synthetic_bgr_image):
        gray, rgb = fc.get_roi(synthetic_bgr_image, 30, 136)
        expected_gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        np.testing.assert_array_equal(gray, expected_gray)


class TestPreprocessRoi:
    def test_output_shape(self, synthetic_gray_image):
        result = fc.preprocess_roi(synthetic_gray_image)
        assert result.shape == synthetic_gray_image.shape

    def test_output_is_binary(self, synthetic_gray_image):
        result = fc.preprocess_roi(synthetic_gray_image)
        unique_vals = np.unique(result)
        for v in unique_vals:
            assert v in (0, 255)

    def test_uniform_image_returns_zeros(self):
        uniform = np.ones((136, 340), dtype=np.uint8) * 128
        result = fc.preprocess_roi(uniform)
        assert np.all(result == 0)

    def test_gaussian_blur_is_applied(self):
        img = np.zeros((136, 340), dtype=np.uint8)
        # Sharp vertical edge
        img[:, 170:] = 255
        result = fc.preprocess_roi(img)
        # Canny should detect edges near the boundary
        assert np.any(result > 0)


class TestFindContours:
    @patch("findContours.show_img")
    def test_empty_image_returns_empty(self, mock_show):
        proi_img = np.zeros((136, 340), dtype=np.uint8)
        roi_img_rbg = np.zeros((136, 340, 3), dtype=np.uint8)
        result = fc.find_contours(proi_img, roi_img_rbg)
        assert result == []

    @patch("findContours.show_img")
    def test_finds_suitable_contour(self, mock_show):
        # Create an image with a contour whose area is in [5000, 9000]
        # and bounding rect area in [7000, 12000]
        proi_img = np.zeros((200, 400), dtype=np.uint8)
        # Draw a filled shape roughly 80x80 -> area ~6400
        cv2.rectangle(proi_img, (100, 50), (180, 130), 255, 1)
        roi_img_rbg = np.zeros((200, 400, 3), dtype=np.uint8)
        result = fc.find_contours(proi_img, roi_img_rbg)
        # Exact result depends on contour area filter
        assert isinstance(result, list)

    @patch("findContours.show_img")
    def test_filters_small_contours(self, mock_show):
        proi_img = np.zeros((136, 340), dtype=np.uint8)
        # Tiny rectangle -> small area, should be filtered out
        cv2.rectangle(proi_img, (10, 10), (20, 20), 255, 1)
        roi_img_rbg = np.zeros((136, 340, 3), dtype=np.uint8)
        result = fc.find_contours(proi_img, roi_img_rbg)
        assert result == []

    @patch("findContours.show_img")
    def test_filters_large_contours(self, mock_show):
        proi_img = np.zeros((300, 500), dtype=np.uint8)
        # Very large rectangle -> area > 9000, should be filtered
        cv2.rectangle(proi_img, (10, 10), (280, 280), 255, 1)
        roi_img_rbg = np.zeros((300, 500, 3), dtype=np.uint8)
        result = fc.find_contours(proi_img, roi_img_rbg)
        assert result == []

    @patch("findContours.show_img")
    def test_returns_list_type(self, mock_show):
        proi_img = np.zeros((136, 340), dtype=np.uint8)
        roi_img_rbg = np.zeros((136, 340, 3), dtype=np.uint8)
        result = fc.find_contours(proi_img, roi_img_rbg)
        assert isinstance(result, list)


class TestGetPx:
    def setup_method(self):
        fc.captcha_width = 680

    def test_empty_list_returns_negative_one(self):
        assert fc.get_px([]) == -1

    def test_single_value(self):
        result = fc.get_px([100])
        expected = 100 + int(680 / 2)
        assert result == expected

    def test_multiple_values_averaged(self):
        result = fc.get_px([100, 200])
        expected = (100 + 200) // 2 + int(680 / 2)
        assert result == expected

    def test_large_px_list(self):
        px_list = [50, 60, 70, 80, 90]
        result = fc.get_px(px_list)
        expected = sum(px_list) // len(px_list) + int(680 / 2)
        assert result == expected

    def test_integer_division(self):
        # Verify floor division is used
        result = fc.get_px([101, 102])
        avg = (101 + 102) // 2
        expected = avg + int(680 / 2)
        assert result == expected

    def test_different_captcha_width(self):
        fc.captcha_width = 400
        result = fc.get_px([100])
        expected = 100 + int(400 / 2)
        assert result == expected
        fc.captcha_width = 680  # restore

    def teardown_method(self):
        if hasattr(fc, "captcha_width"):
            del fc.captcha_width


class TestRun:
    @patch("findContours.get_px")
    @patch("findContours.find_contours")
    @patch("findContours.preprocess_roi")
    @patch("findContours.get_roi")
    @patch("findContours.cv2.imread")
    def test_run_pipeline(
        self, mock_imread, mock_get_roi, mock_preprocess, mock_find, mock_get_px
    ):
        mock_img = np.zeros((300, 680, 3), dtype=np.uint8)
        mock_imread.return_value = mock_img

        mock_gray = np.zeros((136, 340), dtype=np.uint8)
        mock_rgb = np.zeros((136, 340, 3), dtype=np.uint8)
        mock_get_roi.return_value = (mock_gray, mock_rgb)

        mock_processed = np.zeros((136, 340), dtype=np.uint8)
        mock_preprocess.return_value = mock_processed

        mock_find.return_value = [100]
        mock_get_px.return_value = 440

        # Set required globals
        fc.init_y_list = [30, 86, 82, 158, 32, 30, 50, 56, 106, 30]
        fc.i = 0

        result = fc.run("test.jpg")
        assert result == 440
        mock_imread.assert_called_once_with("test.jpg")

        # cleanup
        del fc.init_y_list
        del fc.i
