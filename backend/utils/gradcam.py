# backend/utils/gradcam.py
"""
Grad-CAM utilities (kept for compatibility)
Main computation now happens in inference.py
"""

import torch


class GradCAM:
    """
    Simplified GradCAM - main work done in inference.py
    """

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer

    def generate_cam(self, x):
        """Placeholder - actual heatmap computed in run_inference"""
        return None
