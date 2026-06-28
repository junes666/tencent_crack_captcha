import cv2
import numpy as np
import pytest
from unittest.mock import patch, MagicMock

import matchTemplate as mt


class TestAlpha2White:
    def test_transparent_pixels_become_black(self):
        img = np.zeros((10, 10, 4), dtype=np.uint8)
        img[:, :, :3] = 128  # some color
        img[:, :, 3] = 0  # all transparent
        result = mt.alpha2white(img)
        # All pixels should become [0, 0, 0, 0]
        assert np.all(result[:, :, :3] == 0)
        assert np.all(result[:, :, 3] == 0)

    def test_opaque_pixels_unchanged(self):
        img = np.zeros((10, 10, 4), dtype=np.uint8)
        img[:, :, 0] = 100
        img[:, :, 1] = 150
        img[:, :, 2] = 200
        img[:, :, 3] = 255  # fully opaque
        original = img.copy()
        result = mt.alpha2white(img)
        np.testing.assert_array_equal(result, original)

    def test_mixed_transparency(self, synthetic_rgba_image):
        img = synthetic_rgba_image.copy()
        result = mt.alpha2white(img)
        # Transparent rows (0:10, 126:136) should be zeroed
        assert np.all(result[0:10, :, :3] == 0)
        assert np.all(result[126:136, :, :3] == 0)
        # Opaque rows should keep original color
        assert np.all(result[10:126, :, 0] == 100)
        assert np.all(result[10:126, :, 1] == 150)
        assert np.all(result[10:126, :, 2] == 200)

    def test_single_pixel_transparent(self):
        img = np.zeros((1, 1, 4), dtype=np.uint8)
        img[0, 0] = [100, 200, 50, 128]  # partially transparent
        result = mt.alpha2white(img)
        np.testing.assert_array_equal(result[0, 0], [0, 0, 0, 0])

    def test_single_pixel_opaque(self):
        img = np.zeros((1, 1, 4), dtype=np.uint8)
        img[0, 0] = [100, 200, 50, 255]
        result = mt.alpha2white(img)
        np.testing.assert_array_equal(result[0, 0], [100, 200, 50, 255])

    def test_returns_modified_image(self):
        img = np.zeros((5, 5, 4), dtype=np.uint8)
        img[:, :, 3] = 0
        result = mt.alpha2white(img)
        assert result is img  # modifies in-place


class TestShowImg:
    @patch("matchTemplate.cv2.destroyWindow")
    @patch("matchTemplate.cv2.waitKey", return_value=0)
    @patch("matchTemplate.cv2.imshow")
    def test_show_img_calls_cv2(self, mock_imshow, mock_waitkey, mock_destroy):
        img = np.zeros((10, 10), dtype=np.uint8)
        mt.show_img(img)
        mock_imshow.assert_called_once_with("img", img)
        mock_waitkey.assert_called_once_with(0)
        mock_destroy.assert_called_once_with("img")


class TestGetRoi:
    def test_basic_roi_extraction(self, synthetic_bgr_image):
        img = synthetic_bgr_image
        gray, rgb = mt.get_roi(img, 30, 136)
        h, w, c = img.shape
        expected_width = w - int(w / 2)
        assert rgb.shape == (136, expected_width, 3)
        assert gray.shape == (136, expected_width)

    def test_default_ksize(self, synthetic_bgr_image):
        gray, rgb = mt.get_roi(synthetic_bgr_image, 30)
        assert rgb.shape[0] == 136

    def test_roi_content(self, synthetic_bgr_image):
        img = synthetic_bgr_image
        h, w, c = img.shape
        gray, rgb = mt.get_roi(img, 30, 100)
        np.testing.assert_array_equal(rgb, img[30:130, int(w / 2) : w])

    def test_gray_conversion(self, synthetic_bgr_image):
        gray, rgb = mt.get_roi(synthetic_bgr_image, 30)
        expected = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        np.testing.assert_array_equal(gray, expected)


class TestPreprocessRoi:
    def test_output_shape(self, synthetic_gray_image):
        result = mt.preprocess_roi(synthetic_gray_image)
        assert result.shape == synthetic_gray_image.shape

    def test_output_is_binary(self, synthetic_gray_image):
        result = mt.preprocess_roi(synthetic_gray_image)
        unique_vals = np.unique(result)
        for v in unique_vals:
            assert v in (0, 255)

    def test_uniform_image_no_edges(self):
        uniform = np.ones((136, 340), dtype=np.uint8) * 128
        result = mt.preprocess_roi(uniform)
        assert np.all(result == 0)

    def test_white_region_detected(self):
        img = np.zeros((136, 340), dtype=np.uint8)
        img[30:100, 100:180] = 240
        result = mt.preprocess_roi(img)
        assert np.any(result > 0)


class TestRun:
    @patch("matchTemplate.show_img")
    @patch("matchTemplate.cv2.imread")
    def test_run_reads_images(self, mock_imread, mock_show):
        big_img = np.random.randint(50, 200, (300, 680, 3), dtype=np.uint8)
        # Small RGBA image
        small_img = np.zeros((68, 68, 4), dtype=np.uint8)
        small_img[:, :, :3] = 128
        small_img[:, :, 3] = 255

        mock_imread.side_effect = [big_img, small_img]
        mt.init_y = 30
        mt.run("big.jpg", "small.png")
        assert mock_imread.call_count == 2
        del mt.init_y

    @patch("matchTemplate.show_img")
    @patch("matchTemplate.cv2.imread")
    def test_run_calls_match_template(self, mock_imread, mock_show):
        big_img = np.random.randint(50, 200, (300, 680, 3), dtype=np.uint8)
        small_img = np.zeros((68, 68, 4), dtype=np.uint8)
        small_img[:, :, :3] = 128
        small_img[:, :, 3] = 255

        mock_imread.side_effect = [big_img, small_img]
        mt.init_y = 30
        # Should not raise
        mt.run("big.jpg", "small.png")
        del mt.init_y


class TestRun2:
    @patch("matchTemplate.show_img")
    @patch("matchTemplate.cv2.imread")
    def test_run2_reads_images(self, mock_imread, mock_show):
        big_img = np.random.randint(50, 200, (300, 680, 3), dtype=np.uint8)
        small_img = np.zeros((68, 68, 4), dtype=np.uint8)
        small_img[:, :, :3] = 128
        small_img[:, :, 3] = 255

        mock_imread.side_effect = [big_img, small_img]
        mt.init_y = 30
        mt.run2("big.jpg", "small.png")
        assert mock_imread.call_count == 2
        del mt.init_y

    @patch("matchTemplate.show_img")
    @patch("matchTemplate.cv2.imread")
    def test_run2_template_matching(self, mock_imread, mock_show):
        big_img = np.random.randint(50, 200, (300, 680, 3), dtype=np.uint8)
        small_img = np.zeros((50, 50, 4), dtype=np.uint8)
        small_img[:, :, :3] = 128
        small_img[:, :, 3] = 255

        mock_imread.side_effect = [big_img, small_img]
        mt.init_y = 30
        mt.run2("big.jpg", "small.png")
        del mt.init_y

    @patch("matchTemplate.show_img")
    @patch("matchTemplate.cv2.imread")
    def test_run2_draws_rectangle(self, mock_imread, mock_show):
        big_img = np.random.randint(50, 200, (300, 680, 3), dtype=np.uint8)
        small_img = np.zeros((40, 40, 4), dtype=np.uint8)
        small_img[5:35, 5:35, :3] = 200
        small_img[:, :, 3] = 255

        mock_imread.side_effect = [big_img, small_img]
        mt.init_y = 30
        mt.run2("big.jpg", "small.png")
        # show_img should have been called at least once
        mock_show.assert_called()
        del mt.init_y
