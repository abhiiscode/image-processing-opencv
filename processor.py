 
# processor.py
# All OpenCV image processing functions live here
# Each function takes a numpy array (image) and returns processed image
# Author: Abhishek (abhiiscode)

import cv2
import numpy as np


def to_grayscale(img):
    """Convert image to grayscale - removes all color information"""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # Convert back to BGR so Streamlit can display it
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def edge_detection(img):
    """
    Detect edges using Canny algorithm
    Finds boundaries between different regions in image
    Useful in object detection and image segmentation
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 100, 200)
    return cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)


def blur(img, intensity):
    """
    Apply Gaussian Blur to soften the image
    Higher intensity = more blur
    Kernel size must be odd number
    """
    # Kernel size must be odd - convert intensity to nearest odd number
    k = int(intensity)
    if k % 2 == 0:
        k += 1
    return cv2.GaussianBlur(img, (k, k), 0)


def sharpen(img):
    """
    Sharpen image using a kernel matrix
    Enhances edges and fine details in the image
    """
    kernel = np.array([
        [0, -1, 0],
        [-1, 5, -1],
        [0, -1, 0]
    ])
    return cv2.filter2D(img, -1, kernel)


def brightness(img, value):
    """
    Adjust image brightness
    Positive value = brighter
    Negative value = darker
    """
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    # Clip prevents overflow above 255 or below 0
    v = np.clip(v.astype(int) + value, 0, 255).astype(np.uint8)
    final_hsv = cv2.merge((h, s, v))
    return cv2.cvtColor(final_hsv, cv2.COLOR_HSV2BGR)


def rotate(img, angle):
    """
    Rotate image by given angle without cropping
    Calculates new canvas size to fit rotated image
    """
    h, w = img.shape[:2]
    center = (w // 2, h // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(img, matrix, (w, h))


def flip(img, direction):
    """
    Flip image horizontally or vertically
    direction: 0 = vertical, 1 = horizontal
    """
    return cv2.flip(img, direction)


def emboss(img):
    """
    Apply emboss effect - gives 3D raised look
    Uses custom kernel to create light and shadow effect
    """
    kernel = np.array([
        [-2, -1, 0],
        [-1, 1, 1],
        [0, 1, 2]
    ])
    return cv2.filter2D(img, -1, kernel)


def contour_detection(img):
    """
    Detect and draw contours (outlines) of objects in image
    Useful for shape detection and object counting
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        thresh, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE
    )
    result = img.copy()
    cv2.drawContours(result, contours, -1, (0, 255, 0), 2)
    return result