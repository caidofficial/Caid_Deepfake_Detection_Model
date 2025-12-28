# frontend/components/uploader.py
"""
File uploader component - Handles image upload and preview
"""

import streamlit as st
from PIL import Image


def render_upload_section():
    """
    Render file upload section with preview and metadata

    Returns:
        uploaded_file: The uploaded file object (or None if no file)
    """

    st.subheader("📤 Upload Image")

    # File uploader widget
    uploaded_file = st.file_uploader(
        "Choose an image file",
        type=["jpg", "jpeg", "png"],
        help="Drag and drop or click to browse. Supports JPG and PNG."
    )

    # Show preview and info if file uploaded
    if uploaded_file is not None:
        try:
            # Open the image
            image = Image.open(uploaded_file)

            # Create two columns: Preview on left, Info on right
            col1, col2 = st.columns([1, 1])

            with col1:
                st.caption("👁️ Preview")
                st.image(image, use_column_width=True)

            with col2:
                st.caption("📊 File Information")

                # File details
                st.write(f"**Name:** {uploaded_file.name}")
                st.write(
                    f"**Size:** {uploaded_file.size / (1024*1024):.2f} MB")
                st.write(f"**Type:** {uploaded_file.type}")

                # Image dimensions
                img_width, img_height = image.size
                st.write(f"**Dimensions:** {img_width}×{img_height} px")

                # Aspect ratio
                aspect_ratio = img_width / img_height
                st.write(f"**Aspect Ratio:** {aspect_ratio:.2f}")

        except Exception as e:
            st.error(f"Error loading image: {str(e)}")

    return uploaded_file
