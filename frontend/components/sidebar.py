# frontend/components/sidebar.py
"""
Sidebar component - Left panel with info and settings
"""

import streamlit as st


def render_sidebar():
    """
    Render the sidebar with information and settings

    Returns:
        Placeholder for API status (we'll update it dynamically)
    """

    with st.sidebar:
        st.header("⚙️ Settings & Info")

        # API Status (placeholder - will be updated in main app)
        st.subheader("API Status")
        api_status = st.empty()

        # Information
        st.subheader("📖 About")
        st.markdown("""
        ### How It Works
        1. **Upload** an image (face, photo, etc.)
        2. **Model analyzes** it using ensemble of 3 deep neural networks
        3. **Returns verdict:** REAL or FAKE
        4. **Shows heatmap** explaining where model focused
        
        ### Model Details
        - **Architecture:** Ensemble (ResNet50 + EfficientNet + DenseNet)
        - **Accuracy:** 99.97% on validation set
        - **Training Data:** CAID dataset (~6000 real + 6000 fake images)
        - **Speed:** ~2-3 seconds per image
        
        ### How to Interpret Results
        - **REAL:** Image appears authentic
        - **FAKE:** Image appears AI-generated or manipulated
        - **Confidence:** How certain the model is (0-100%)
        
        ### Heatmap Explanation
        - **Red/Hot colors:** Areas the model focused on
        - **Blue/Cool colors:** Areas of less importance
        - **Eyes, mouth, edges:** Most informative regions
        
        ### Limitations
        ⚠️ Not 100% accurate - no system is perfect!
        - Works best on faces (50x50 pixels minimum)
        - May struggle with heavily compressed images
        - Trained on specific deepfake types
        """)

        # Footer
        st.markdown("---")
        st.caption("🚀 Built with FastAPI + Streamlit + PyTorch")
        st.caption("📚 Ensemble: ResNet50 + EfficientNet-B0 + DenseNet121")

        return api_status
