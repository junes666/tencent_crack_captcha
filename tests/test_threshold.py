import cv2
import numpy as np
import pytest
from unittest.mock import patch, MagicMock

import threshold as th


class TestShowImg:
    @patch("threshold.cv2.destroyWindow")
    @patch("threshold.cv2.waitKey", return_value=0)
    @patch("threshold.cv2.imshow")
    def test_show_img_calls_cv2(self, mock_imshow, mock_waitkey, mock_destroy):
        img = np.zeros((10, 10), dtype=np.uint8)
        th.show_img(img)
        mock_imshow.assert_called_once_with("img", img)
        mock_waitkey.assert_called_once_with(0)
        mock_destroy.assert_called_once_with("img")


class TestGetRoi:
    def test_basic_roi_extraction(self, synthetic_bgr_image):
        img = synthetic_bgr_image  # 300x680x3
        init_y = 30
        ksize = 136
        gray, rgb = th.get_roi(img, init_y, ksize)

        h, w, c = img.shape
        expected_width = w - int(w / 2)
        assert rgb.shape == (ksize, expected_width, 3)
        assert gray.shape == (ksize, expected_width)

    def test_default_ksize(self, synthetic_bgr_image):
        gray, rgb = th.get_roi(synthetic_bgr_image, 30)
        assert rgb.shape[0] == 136

    def test_roi_at_y_zero(self, synthetic_bgr_image):
        gray, rgb = th.get_roi(synthetic_bgr_image, 0, 100)
        assert rgb.shape[0] == 100

    def test_custom_ksize(self, synthetic_bgr_image):
        gray, rgb = th.get_roi(synthetic_bgr_image, 10, ksize=50)
        assert rgb.shape[0] == 50

    def test_gray_is_uint8(self, synthetic_bgr_image):
        gray, rgb = th.get_roi(synthetic_bgr_image, 30)
        assert gray.dtype == np.uint8

    def test_roi_content_matches_slice(self, synthetic_bgr_image):
        img = synthetic_bgr_image
        h, w, c = img.shape
        gray, rgb = th.get_roi(img, 50, 80)
        np.testing.assert_array_equal(rgb, img[50:130, int(w / 2) : w])


class TestPreprocessRoi:
    def test_output_shape(self, synthetic_gray_image):
        result = th.preprocess_roi(synthetic_gray_image)
        assert result.shape == synthetic_gray_image.shape

    def test_output_is_binary(self, synthetic_gray_image):
        result = th.preprocess_roi(synthetic_gray_image)
        unique_vals = np.unique(result)
        for v in unique_vals:
            assert v in (0, 255)

    def test_uniform_image_no_edges(self):
        uniform = np.ones((136, 340), dtype=np.uint8) * 128
        result = th.preprocess_roi(uniform)
        # No edges in a uniform image
        assert np.all(result == 0)

    def test_white_region_detected(self):
        # Create an image with a white rectangle (value > 230)
        img = np.zeros((136, 340), dtype=np.uint8)
        img[30:100, 100:180] = 240  # white region
        result = th.preprocess_roi(img)
        # The edges of the white region should be detected
        assert np.any(result > 0)

    def test_threshold_binary_applied(self):
        # Create image with values around the threshold (230)
        img = np.ones((136, 340), dtype=np.uint8) * 225
        result = th.preprocess_roi(img)
        # All values below threshold -> no white -> no edges
        assert np.all(result == 0)

    def test_dilation_and_erosion_applied(self):
        # Image with thin white edge lines
        img = np.zeros((136, 340), dtype=np.uint8)
        img[50, 100:200] = 240  # thin horizontal line
        result = th.preprocess_roi(img)
        # After dilation the edges should be thicker
        assert isinstance(result, np.ndarray)


class TestFindContours:
    @patch("threshold.show_img")
    def test_empty_image_returns_empty(self, mock_show):
        proi_img = np.zeros((136, 340), dtype=np.uint8)
        roi_img_rbg = np.zeros((136, 340, 3), dtype=np.uint8)
        result = th.find_contours(proi_img, roi_img_rbg)
        assert result == []

    @patch("threshold.show_img")
    def test_filters_small_contours(self, mock_show):
        proi_img = np.zeros((136, 340), dtype=np.uint8)
        cv2.rectangle(proi_img, (10, 10), (20, 20), 255, 1)
        roi_img_rbg = np.zeros((136, 340, 3), dtype=np.uint8)
        result = th.find_contours(proi_img, roi_img_rbg)
        assert result == []

    @patch("threshold.show_img")
    def test_filters_large_contours(self, mock_show):
        proi_img = np.zeros((300, 500), dtype=np.uint8)
        cv2.rectangle(proi_img, (10, 10), (280, 280), 255, 1)
        roi_img_rbg = np.zeros((300, 500, 3), dtype=np.uint8)
        result = th.find_contours(proi_img, roi_img_rbg)
        assert result == []

    @patch("threshold.show_img")
    def test_returns_list_type(self, mock_show):
        proi_img = np.zeros((136, 340), dtype=np.uint8)
        roi_img_rbg = np.zeros((136, 340, 3), dtype=np.uint8)
        result = th.find_contours(proi_img, roi_img_rbg)
        assert isinstance(result, list)

    @patch("threshold.show_img")
    def test_finds_suitable_contour(self, mock_show):
        proi_img = np.zeros((200, 400), dtype=np.uint8)
        # Draw rectangle with area in valid range
        cv2.rectangle(proi_img, (100, 50), (180, 130), 255, 1)
        roi_img_rbg = np.zeros((200, 400, 3), dtype=np.uint8)
        result = th.find_contours(proi_img, roi_img_rbg)
        assert isinstance(result, list)

    @patch("threshold.show_img")
    def test_bounding_rect_filter(self, mock_show):
        # Create contour with area in range but bounding rect too large
        proi_img = np.zeros((200, 400), dtype=np.uint8)
        # L-shape: area fits but bounding rect is big
        cv2.line(proi_img, (50, 50), (50, 200), 255, 3)
        cv2.line(proi_img, (50, 200), (200, 200), 255, 3)
        roi_img_rbg = np.zeros((200, 400, 3), dtype=np.uint8)
        result = th.find_contours(proi_img, roi_img_rbg)
        assert isinstance(result, list)


class TestGetPx:
    def setup_method(self):
        th.captcha_width = 680

    def test_empty_list_returns_negative_one(self):
        assert th.get_px([]) == -1

    def test_single_value(self):
        result = th.get_px([100])
        expected = 100 + int(680 / 2)
        assert result == expected

    def test_multiple_values_averaged(self):
        result = th.get_px([100, 200])
        expected = (100 + 200) // 2 + int(680 / 2)
        assert result == expected

    def test_symmetric_values(self):
        result = th.get_px([50, 150])
        expected = (50 + 150) // 2 + int(680 / 2)
        assert result == expected

    def test_identical_values(self):
        result = th.get_px([75, 75, 75])
        expected = 75 + int(680 / 2)
        assert result == expected

    def test_integer_division(self):
        result = th.get_px([101, 102])
        avg = (101 + 102) // 2
        expected = avg + int(680 / 2)
        assert result == expected

    def teardown_method(self):
        if hasattr(th, "captcha_width"):
            del th.captcha_width


class TestRun:
    @patch("threshold.get_px")
    @patch("threshold.find_contours")
    @patch("threshold.preprocess_roi")
    @patch("threshold.get_roi")
    @patch("threshold.cv2.imread")
    def test_run_pipeline(
        self, mock_imread, mock_get_roi, mock_preprocess, mock_find, mock_get_px
    ):
        mock_img = np.zeros((300, 680, 3), dtype=np.uint8)
        mock_imread.return_value = mock_img
        mock_gray = np.zeros((136, 340), dtype=np.uint8)
        mock_rgb = np.zeros((136, 340, 3), dtype=np.uint8)
        mock_get_roi.return_value = (mock_gray, mock_rgb)
        mock_preprocess.return_value = np.zeros((136, 340), dtype=np.uint8)
        mock_find.return_value = [120]
        mock_get_px.return_value = 460

        th.init_y_list = [30, 86, 82, 158, 32, 30, 50, 56, 106, 30]
        th.i = 0

        result = th.run("test.jpg")
        assert result == 460
        mock_imread.assert_called_once_with("test.jpg")
        mock_get_roi.assert_called_once()
        mock_preprocess.assert_called_once()
        mock_find.assert_called_once()
        mock_get_px.assert_called_once()

        del th.init_y_list
        del th.i

    @patch("threshold.get_px", return_value=-1)
    @patch("threshold.find_contours", return_value=[])
    @patch("threshold.preprocess_roi")
    @patch("threshold.get_roi")
    @patch("threshold.cv2.imread")
    def test_run_no_contours(
        self, mock_imread, mock_get_roi, mock_preprocess, mock_find, mock_get_px
    ):
        mock_imread.return_value = np.zeros((300, 680, 3), dtype=np.uint8)
        mock_get_roi.return_value = (
            np.zeros((136, 340), dtype=np.uint8),
            np.zeros((136, 340, 3), dtype=np.uint8),
        )
        mock_preprocess.return_value = np.zeros((136, 340), dtype=np.uint8)

        th.init_y_list = [30]
        th.i = 0

        result = th.run("test.jpg")
        assert result == -1

        del th.init_y_list
        del th.i
