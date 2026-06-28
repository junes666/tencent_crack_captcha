import cv2
import numpy as np
import pytest


@pytest.fixture
def synthetic_bgr_image():
    """Create a synthetic 300x680x3 BGR image for testing."""
    img = np.random.randint(50, 200, (300, 680, 3), dtype=np.uint8)
    return img


@pytest.fixture
def synthetic_gray_image():
    """Create a synthetic 136x340 grayscale image for testing."""
    return np.random.randint(0, 255, (136, 340), dtype=np.uint8)


@pytest.fixture
def synthetic_rgba_image():
    """Create a synthetic 136x68x4 RGBA image with some transparent pixels."""
    img = np.zeros((136, 68, 4), dtype=np.uint8)
    # Fill most pixels as opaque with some color
    img[:, :, 0] = 100  # B
    img[:, :, 1] = 150  # G
    img[:, :, 2] = 200  # R
    img[:, :, 3] = 255  # A (fully opaque)
    # Make some pixels transparent
    img[0:10, :, 3] = 0
    img[126:136, :, 3] = 0
    return img


@pytest.fixture
def image_with_rectangle():
    """Create a grayscale image with a known rectangle contour suitable for
    captcha gap detection testing."""
    img = np.zeros((136, 340), dtype=np.uint8)
    # Draw a white filled rectangle that will produce a contour
    # with area ~6000-8000 and bounding rect area ~7000-10000
    cv2.rectangle(img, (100, 20), (180, 100), 255, -1)
    return img
