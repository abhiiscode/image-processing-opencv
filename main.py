 
# main.py
# Image Processing App using OpenCV
# Upload any image and apply various OpenCV processing techniques
# Each filter demonstrates a real OpenCV concept used in Computer Vision
# This project shows: image manipulation, filtering, transformations
# Author: Abhishek (abhiiscode)

import streamlit as st
import cv2
import numpy as np
from PIL import Image
from processor import (
    to_grayscale, edge_detection, blur, sharpen,
    brightness, rotate, flip, emboss, contour_detection
)

st.set_page_config(
    page_title="Image Processing - OpenCV",
    page_icon="🖼️",
    layout="wide"
)

st.title("Image Processing with OpenCV")
st.caption("Upload an image and apply real Computer Vision techniques using OpenCV.")
st.divider()

# File uploader - accepts common image formats
uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "bmp", "webp"]
)

if uploaded_file:
    # Step 1 - Read uploaded file into PIL Image
    pil_image = Image.open(uploaded_file)

    # Step 2 - Convert PIL to numpy array (OpenCV format)
    # OpenCV works with numpy arrays not PIL images
    img_array = np.array(pil_image)

    # Step 3 - Convert RGB to BGR
    # PIL uses RGB but OpenCV uses BGR color order
    if len(img_array.shape) == 3 and img_array.shape[2] == 3:
        img_bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
    else:
        img_bgr = img_array

    st.divider()

    # Show original image stats
    h, w = img_bgr.shape[:2]
    col1, col2, col3 = st.columns(3)
    col1.metric("Width", str(w) + " px")
    col2.metric("Height", str(h) + " px")
    col3.metric("Channels", img_bgr.shape[2] if len(img_bgr.shape) == 3 else 1)

    st.divider()

    # Select processing filter
    st.subheader("Choose a Filter")
    filter_option = st.selectbox(
        "Select OpenCV filter to apply",
        [
            "Original",
            "Grayscale",
            "Edge Detection (Canny)",
            "Gaussian Blur",
            "Sharpen",
            "Brightness Adjustment",
            "Rotate",
            "Flip",
            "Emboss Effect",
            "Contour Detection"
        ]
    )

    # Show controls based on selected filter
    result = img_bgr.copy()

    if filter_option == "Original":
        # No processing - show original
        result = img_bgr

    elif filter_option == "Grayscale":
        # Remove color - convert to black and white
        result = to_grayscale(img_bgr)

    elif filter_option == "Edge Detection (Canny)":
        # Detect edges - highlights boundaries of objects
        result = edge_detection(img_bgr)

    elif filter_option == "Gaussian Blur":
        # Blur intensity slider - higher = more blur
        intensity = st.slider("Blur Intensity", 1, 51, 5, step=2)
        result = blur(img_bgr, intensity)

    elif filter_option == "Sharpen":
        # Enhance edges and details
        result = sharpen(img_bgr)

    elif filter_option == "Brightness Adjustment":
        # Positive = brighter, Negative = darker
        value = st.slider("Brightness", -100, 100, 0)
        result = brightness(img_bgr, value)

    elif filter_option == "Rotate":
        # Rotate by any angle
        angle = st.slider("Rotation Angle", -180, 180, 0)
        result = rotate(img_bgr, angle)

    elif filter_option == "Flip":
        # Flip direction selector
        direction = st.radio(
            "Flip Direction",
            ["Horizontal", "Vertical"]
        )
        flip_code = 1 if direction == "Horizontal" else 0
        result = flip(img_bgr, flip_code)

    elif filter_option == "Emboss Effect":
        # 3D raised effect using custom kernel
        result = emboss(img_bgr)

    elif filter_option == "Contour Detection":
        # Draw green outlines around detected objects
        result = contour_detection(img_bgr)

    # Step 4 - Convert result back from BGR to RGB for display
    result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)
    result_pil = Image.fromarray(result_rgb)

    # Show original and processed side by side
    st.divider()
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Original")
        st.image(pil_image, use_column_width=True)
    with col2:
        st.subheader("Processed - " + filter_option)
        st.image(result_pil, use_column_width=True)

    # Download processed image
    st.divider()
    from io import BytesIO
    buf = BytesIO()
    result_pil.save(buf, format="PNG")
    st.download_button(
        label="Download Processed Image",
        data=buf.getvalue(),
        file_name="processed_" + uploaded_file.name,
        mime="image/png"
    )

    st.divider()
    st.subheader("What Each Filter Does")
    st.write("Grayscale - removes color, converts to black and white")
    st.write("Edge Detection - finds boundaries between objects using Canny algorithm")
    st.write("Gaussian Blur - softens image by averaging neighboring pixels")
    st.write("Sharpen - enhances edges and fine details using kernel matrix")
    st.write("Brightness - adjusts pixel intensity values up or down")
    st.write("Rotate - rotates image around center point by given angle")
    st.write("Flip - mirrors image horizontally or vertically")
    st.write("Emboss - creates 3D raised effect using light and shadow kernel")
    st.write("Contour Detection - draws green outlines around detected object shapes")
