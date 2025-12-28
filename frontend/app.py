"""
Main Streamlit application for Deepfake Detection
Orchestrates all components and handles API communication
"""

import streamlit as st
import requests
import time
from config import API_URL, API_TIMEOUT, PAGE_CONFIG, MESSAGES
from components.sidebar import render_sidebar
from components.uploader import render_upload_section
from components.results_display import render_results


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(**PAGE_CONFIG)

# Custom CSS for better styling
st.markdown("""
<style>
    /* Main content area */
    .block-container {
        padding: 2rem 3rem;
        max-width: 1200px;
    }
    
    /* Headers */
    h1 {
        color: #0066cc;
        text-align: center;
        margin-bottom: 10px;
    }
    
    /* Buttons */
    .stButton > button {
        background-color: #0066cc;
        color: white;
        font-weight: bold;
    }
    
    .stButton > button:hover {
        background-color: #0052a3;
    }
</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

api_status_placeholder = render_sidebar()


# ==========================================
# MAIN CONTENT - HEADER
# ==========================================

st.title(PAGE_CONFIG["page_title"])
st.markdown(f"### {MESSAGES['subtitle']}")

# Check API health on page load
try:
    response = requests.get(f"{API_URL}/", timeout=5)
    if response.status_code == 200:
        api_status_placeholder.success("✅ API is running")
    else:
        api_status_placeholder.error(f"❌ API error: {response.status_code}")
except requests.exceptions.ConnectionError:
    api_status_placeholder.error(f"❌ Cannot connect to {API_URL}")
except Exception as e:
    api_status_placeholder.error(f"❌ API error: {str(e)}")

st.markdown("---")


# ==========================================
# UPLOAD AND ANALYSIS SECTION
# ==========================================

# Upload file
uploaded_file = render_upload_section()

# Show analyze button if file is uploaded
if uploaded_file is not None:

    # Create columns for button placement
    col1, col2, col3 = st.columns([1, 1, 1])

    with col2:
        analyze_button = st.button(
            "🔍 Analyze Image",
            use_container_width=True,
            type="primary",
            key="analyze_btn"
        )

    # When button clicked, send to FastAPI
    if analyze_button:
        # Show loading indicator
        with st.spinner(MESSAGES["analyzing"]):
            try:
                # Prepare file for upload
                print(f"DEBUG: Uploading to {API_URL}/predict")
                print(
                    f"DEBUG: File name: {uploaded_file.name}, Size: {uploaded_file.size}")

                files = {
                    "image": (
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                        uploaded_file.type
                    )
                }

                # Send to FastAPI backend
                print(f"DEBUG: Sending request...")
                start_time = time.time()

                response = requests.post(
                    f"{API_URL}/predict",
                    files=files,
                    timeout=API_TIMEOUT
                )

                elapsed_time = time.time() - start_time

                print(f"DEBUG: Response status: {response.status_code}")
                print(f"DEBUG: Response headers: {response.headers}")

                # Check response
                if response.status_code == 200:
                    try:
                        # Try to parse as JSON
                        result = response.json()

                        print(f"DEBUG: Parsed JSON successfully")
                        print(f"DEBUG: Result keys: {result.keys()}")
                        print(
                            f"DEBUG: Heatmap URL length: {len(result.get('heatmap_url', ''))}")

                        # Display results
                        st.markdown("---")
                        render_results(result)

                        # Show processing time
                        st.caption(
                            f"⏱️ Processed in {elapsed_time:.2f} seconds")

                    except ValueError as json_error:
                        st.error(f"❌ Invalid JSON response: {str(json_error)}")
                        st.error(
                            f"Response content type: {response.headers.get('content-type')}")
                        st.write(
                            f"Response (first 500 chars): {response.text[:500]}")

                else:
                    # API returned error
                    st.error(f"❌ API Error: Status {response.status_code}")
                    try:
                        error_detail = response.json().get("detail", response.text)
                    except:
                        error_detail = response.text
                    st.error(f"Details: {error_detail}")

            except requests.exceptions.Timeout:
                st.error(MESSAGES["error_timeout"])

            except requests.exceptions.ConnectionError as conn_error:
                st.error(MESSAGES["error_api"])
                st.write(f"Connection Error: {str(conn_error)}")

            except Exception as e:
                st.error(f"❌ Unexpected error: {str(e)}")
                import traceback
                st.write(traceback.format_exc())


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")
st.markdown("""
### ⚖️ Legal Disclaimer

This tool is **for educational and research purposes only**.

- **Not 100% accurate:** No deepfake detector is perfect
- **Use responsibly:** Results should be verified by humans for critical decisions
- **Limitations:** Works best on clearly synthetic images with obvious artifacts
- **False positives:** May misclassify heavily compressed or unusual images

*By using this tool, you accept these limitations.*
""")
