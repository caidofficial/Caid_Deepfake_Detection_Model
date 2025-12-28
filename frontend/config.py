# frontend/config.py
"""
Configuration file for Streamlit frontend
Centralized settings for API, UI, and messages
"""

import os

# Get API URL from environment (Docker sets this)
# If not in Docker, use localhost
API_URL = os.getenv("API_URL", "http://localhost:8000")
API_TIMEOUT = 30  # Request timeout in seconds

# Page Configuration
PAGE_CONFIG = {
    "page_title": "🔍 Deepfake Detector",
    "page_icon": "🔍",
    "layout": "wide",
    "initial_sidebar_state": "expanded"
}

# Messages (for consistency across app)
MESSAGES = {
    "subtitle": "Detect deepfake images using AI-powered ensemble models",
    "analyzing": "🔍 Analyzing image... This may take a few seconds",
    "error_api": "❌ Cannot connect to API. Make sure backend is running at " + API_URL,
    "error_timeout": "⏱️ Request timeout. API took too long to respond.",
    "success": "✅ Analysis complete!"
}
