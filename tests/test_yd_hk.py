import sys
import os

import cv2
import numpy as np
import pytest
from unittest.mock import patch, MagicMock

# Add wangyi directory to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "wangyi"))
import yd_hk


class TestShowImg:
    @patch("yd_hk.cv2.destroyWindow")
    @patch("yd_hk.cv2.waitKey", return_value=0)
    @patch("yd_hk.cv2.imshow")
    def test_show_img_calls_cv2(self, mock_imshow, mock_waitkey, mock_destroy):
        img = np.zeros((10, 10), dtype=np.uint8)
        yd_hk.show_img(img)
        mock_imshow.assert_called_once_with("img", img)
        mock_waitkey.assert_called_once_with(0)
        mock_destroy.assert_called_once_with("img")


class TestAlpha2White:
    def test_transparent_pixels_become_black(self):
        img = np.zeros((10, 10, 4), dtype=np.uint8)
        img[:, :, :3] = 128
        img[:, :, 3] = 0  # all transparent
        result = yd_hk.alpha2white(img)
        assert np.all(result[:, :, :3] == 0)

    def test_opaque_pixels_unchanged(self):
        img = np.zeros((10, 10, 4), dtype=np.uint8)
        img[:, :, 0] = 100
        img[:, :, 1] = 150
        img[:, :, 2] = 200
        img[:, :, 3] = 255
        original = img.copy()
        result = yd_hk.alpha2white(img)
        np.testing.assert_array_equal(result, original)

    def test_mixed_transparency(self, synthetic_rgba_image):
        img = synthetic_rgba_image.copy()
        result = yd_hk.alpha2white(img)
        assert np.all(result[0:10, :, :3] == 0)
        assert np.all(result[126:136, :, :3] == 0)
        assert np.all(result[10:126, :, 0] == 100)

    def test_partially_transparent(self):
        img = np.zeros((3, 3, 4), dtype=np.uint8)
        img[0, 0] = [50, 100, 150, 128]  # partially transparent
        img[1, 1] = [50, 100, 150, 255]  # opaque
        img[2, 2] = [50, 100, 150, 0]  # fully transparent
        result = yd_hk.alpha2white(img)
        np.testing.assert_array_equal(result[0, 0], [0, 0, 0, 0])
        np.testing.assert_array_equal(result[1, 1], [50, 100, 150, 255])
        np.testing.assert_array_equal(result[2, 2], [0, 0, 0, 0])

    def test_returns_same_object(self):
        img = np.zeros((5, 5, 4), dtype=np.uint8)
        img[:, :, 3] = 255
        result = yd_hk.alpha2white(img)
        assert result is img


class TestFindPartAboutHk:
    def test_basic_detection(self):
        # Create RGBA image where rows 20-80 have content
        img = np.zeros((158, 60, 4), dtype=np.uint8)
        img[20:80, :, :3] = 200
        img[20:80, :, 3] = 255
        # Convert transparent to black first
        img = yd_hk.alpha2white(img)
        # Convert to BGR for find_part_about_hk
        bgr_img = img[:, :, :3].copy()

        min_part, max_part, hk_img = yd_hk.find_part_about_hk(bgr_img)
        assert min_part == 20
        assert max_part == 79

    def test_safe_space_parameter(self):
        img = np.zeros((158, 60, 3), dtype=np.uint8)
        img[30:70, :, :] = 200

        min_part, max_part, hk_img = yd_hk.find_part_about_hk(img, safe_space=10)
        assert hk_img.shape[0] == (max_part - min_part) + 2 * 10

    def test_returns_cropped_image(self):
        img = np.zeros((158, 60, 3), dtype=np.uint8)
        img[40:90, :, :] = 150

        min_part, max_part, hk_img = yd_hk.find_part_about_hk(img, safe_space=5)
        assert hk_img.shape[1] == 60  # width preserved
        assert hk_img.shape[2] == 3  # channels preserved

    def test_full_image_content(self):
        img = np.ones((100, 50, 3), dtype=np.uint8) * 100
        min_part, max_part, hk_img = yd_hk.find_part_about_hk(img, safe_space=0)
        assert min_part == 0
        assert max_part == 99


class TestGetRoi:
    def test_basic_roi_extraction(self, synthetic_bgr_image):
        img = synthetic_bgr_image  # 300x680x3
        gray, rgb = yd_hk.get_roi(img, 50, 100, safe_space=5)
        expected_height = (100 - 50) + 2 * 5
        assert rgb.shape[0] == expected_height
        assert rgb.shape[1] == img.shape[1]  # full width

    def test_safe_space_default(self, synthetic_bgr_image):
        gray, rgb = yd_hk.get_roi(synthetic_bgr_image, 50, 100)
        # default safe_space=5, +2 offset
        expected_height = (100 - 50) + 2 * 5
        assert rgb.shape[0] == expected_height

    def test_full_width_roi(self, synthetic_bgr_image):
        img = synthetic_bgr_image
        gray, rgb = yd_hk.get_roi(img, 50, 100)
        assert rgb.shape[1] == img.shape[1]

    def test_gray_conversion(self, synthetic_bgr_image):
        gray, rgb = yd_hk.get_roi(synthetic_bgr_image, 50, 100)
        expected_gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        np.testing.assert_array_equal(gray, expected_gray)

    def test_gray_dtype(self, synthetic_bgr_image):
        gray, rgb = yd_hk.get_roi(synthetic_bgr_image, 50, 100)
        assert gray.dtype == np.uint8

    def test_custom_safe_space(self, synthetic_bgr_image):
        gray, rgb = yd_hk.get_roi(synthetic_bgr_image, 50, 100, safe_space=10)
        expected_height = (100 - 50) + 2 * 10
        assert rgb.shape[0] == expected_height


class TestRun:
    @patch("yd_hk.show_img")
    @patch("yd_hk.cv2.imshow")
    @patch("yd_hk.cv2.imread")
    def test_run_pipeline(self, mock_imread, mock_imshow, mock_show):
        # Create small RGBA image with content in middle
        small_img = np.zeros((158, 60, 4), dtype=np.uint8)
        small_img[30:120, 5:55, :3] = 200
        small_img[30:120, 5:55, 3] = 255

        # Create big image
        big_img = np.random.randint(50, 200, (300, 320, 3), dtype=np.uint8)

        mock_imread.side_effect = [small_img, big_img]

        yd_hk.run(1)
        assert mock_imread.call_count == 2

    @patch("yd_hk.show_img")
    @patch("yd_hk.cv2.imshow")
    @patch("yd_hk.cv2.imread")
    def test_run_calls_match_template(self, mock_imread, mock_imshow, mock_show):
        small_img = np.zeros((158, 60, 4), dtype=np.uint8)
        small_img[30:120, 5:55, :3] = 200
        small_img[30:120, 5:55, 3] = 255

        big_img = np.random.randint(50, 200, (300, 320, 3), dtype=np.uint8)

        mock_imread.side_effect = [small_img, big_img]

        # Should complete without error
        yd_hk.run(1)
        mock_show.assert_called()

    @patch("yd_hk.show_img")
    @patch("yd_hk.cv2.imshow")
    @patch("yd_hk.cv2.imread")
    def test_run_with_different_index(self, mock_imread, mock_imshow, mock_show):
        small_img = np.zeros((158, 60, 4), dtype=np.uint8)
        small_img[20:100, :, :3] = 150
        small_img[20:100, :, 3] = 255

        big_img = np.random.randint(50, 200, (200, 320, 3), dtype=np.uint8)

        mock_imread.side_effect = [small_img, big_img]

        yd_hk.run(5)
        # Verify it tried to read the right file paths
        mock_imread.assert_any_call("./5.png", -1)
        mock_imread.assert_any_call("./5.jpg")
