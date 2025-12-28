# frontend/components/results_display.py
"""
Results display component - Shows prediction results and heatmap
"""

import streamlit as st
from PIL import Image
import base64
import io


def render_results(result):
    """
    Display prediction results beautifully

    Args:
        result: Dictionary from FastAPI with keys:
               - label: "REAL" or "FAKE"
               - confidence: float (0-1)
               - confidence_real: float (probability of REAL)
               - confidence_fake: float (probability of FAKE)
               - heatmap_url: base64-encoded PNG image
    """

    # Extract results
    label = result.get("label", "UNKNOWN")
    confidence = result.get("confidence", 0)
    prob_real = result.get("confidence_real", 0)
    prob_fake = result.get("confidence_fake", 0)
    heatmap_url = result.get("heatmap_url", "")

    # Color code based on verdict
    if label == "FAKE":
        verdict_color = "🚨"
        box_color = "#ff6b6b"  # Red
        explanation = "⚠️ This image appears to be **AI-generated or synthetic**"
    elif label == "REAL":
        verdict_color = "✅"
        box_color = "#51cf66"  # Green
        explanation = "✓ This image appears to be **authentic**"
    else:
        verdict_color = "❓"
        box_color = "#ffd93d"  # Yellow
        explanation = "? Unable to determine authenticity"

    # ===== MAIN VERDICT BOX =====
    st.markdown(f"""
    <div style="
        background-color: {box_color};
        padding: 25px;
        border-radius: 10px;
        text-align: center;
        color: white;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    ">
        <h2 style="margin: 0;">{verdict_color} {label} IMAGE</h2>
        <p style="margin: 10px 0 0 0; font-size: 16px;">{explanation}</p>
    </div>
    """, unsafe_allow_html=True)

    # ===== CONFIDENCE METRICS =====
    st.subheader("📊 Analysis Metrics")
    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            label="Overall Confidence",
            value=f"{confidence*100:.2f}%",
            help="How confident the model is in its prediction"
        )

    with col2:
        st.metric(
            label="Processing Status",
            value="✅ Complete",
            help="Analysis finished successfully"
        )

    # ===== PROBABILITY BREAKDOWN =====
    st.subheader("🎯 Model Probabilities")
    st.markdown("Detailed breakdown of the model's probability distribution:")

    prob_col1, prob_col2 = st.columns(2)

    with prob_col1:
        st.write("**Real Image Probability**")
        st.progress(prob_real, text=f"{prob_real*100:.2f}%")

    with prob_col2:
        st.write("**Fake Image Probability**")
        st.progress(prob_fake, text=f"{prob_fake*100:.2f}%")

    # ===== HEATMAP VISUALIZATION =====
    if heatmap_url:
        st.subheader("🔥 AI Attention Heatmap (Grad-CAM)")

        st.markdown("""
        This visualization shows **WHERE** the model focused to make its decision:
        
        | Color | Meaning |
        |-------|---------|
        | 🔴 **Red** | Strong detection signal (High importance) |
        | 🟠 **Orange** | Medium-high importance |
        | 🟡 **Yellow** | Medium importance |
        | 🟢 **Green** | Low-medium importance |
        | 🔵 **Blue** | Low importance |
        
        **Key Insight:** Eyes, mouth, and facial edges are most informative for detection.
        """)

        try:
            # Decode base64 image
            if "," in heatmap_url:
                heatmap_data = heatmap_url.split(",")[1]
            else:
                heatmap_data = heatmap_url

            # Convert to image
            heatmap_image = Image.open(
                io.BytesIO(base64.b64decode(heatmap_data)))

            # Display with full width
            st.image(
                heatmap_image,
                caption="Model's Focus Map - Warmer colors = Higher importance",
                use_column_width=True
            )

        except Exception as e:
            st.warning(f"⚠️ Could not display heatmap: {str(e)}")
    else:
        st.info("ℹ️ Heatmap visualization not available for this prediction")

    st.markdown("---")
