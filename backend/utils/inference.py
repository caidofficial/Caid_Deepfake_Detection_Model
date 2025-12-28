# backend/utils/inference.py
import torch
import base64
import io
from PIL import Image
import numpy as np
import cv2


def run_inference(image_tensor, model, device, grad_cam=None):
    """
    Run model inference with Grad-CAM heatmap

    Args:
        image_tensor: Preprocessed image (1, 3, 224, 224)
        model: Loaded PyTorch model
        device: 'cuda' or 'cpu'
        grad_cam: GradCAM instance (optional)

    Returns:
        Dictionary with prediction, confidence, and heatmap
    """

    model.eval()

    # ===== FORWARD PASS (with gradients for Grad-CAM) =====
    image_for_grad = image_tensor.clone().to(device)
    image_for_grad.requires_grad = True

    outputs = model(image_for_grad)

    # Get probabilities
    probs = torch.softmax(outputs, dim=1)
    prob_real = probs[0, 0].item()
    prob_fake = probs[0, 1].item()

    pred_class = 1 if prob_fake > prob_real else 0
    confidence = max(prob_real, prob_fake)

    # ===== COMPUTE GRAD-CAM =====
    try:
        # Get the fake class score
        fake_score = outputs[0, 1]

        # Backward pass
        fake_score.backward()

        # Get input gradients
        input_grads = image_for_grad.grad  # Shape: (1, 3, 224, 224)

        # Compute heatmap from gradients
        # Method: Average absolute gradients across color channels
        heatmap = torch.abs(input_grads).mean(dim=1)  # (1, 224, 224)
        heatmap = heatmap[0].detach().cpu().numpy()  # (224, 224)

        # Normalize to 0-1
        heatmap = (heatmap - heatmap.min()) / \
            (heatmap.max() - heatmap.min() + 1e-8)

        # Apply Gaussian blur for smoothness
        heatmap = cv2.GaussianBlur(heatmap, (11, 11), 0)

        # Create visualization
        heatmap_image = create_heatmap_overlay(heatmap, image_tensor)

    except Exception as e:
        print(f"⚠️ Grad-CAM error: {str(e)}, using fallback...")
        heatmap_image = create_simple_heatmap(image_tensor)

    # Convert to base64
    buffer = io.BytesIO()
    heatmap_image.save(buffer, format="PNG")
    buffer.seek(0)
    heatmap_base64 = base64.b64encode(buffer.getvalue()).decode()

    return {
        "label": "FAKE" if pred_class == 1 else "REAL",
        "confidence": float(confidence),
        "confidence_real": float(prob_real),
        "confidence_fake": float(prob_fake),
        "heatmap_url": f"data:image/png;base64,{heatmap_base64}"
    }


def create_heatmap_overlay(heatmap, original_image_tensor):
    """
    Create heatmap overlay on original image

    Args:
        heatmap: Numpy array (224, 224) with values 0-1
        original_image_tensor: Original image tensor (1, 3, 224, 224)

    Returns:
        PIL Image with heatmap overlay
    """

    try:
        # Step 1: Convert heatmap to 0-255 and apply colormap
        heatmap_uint8 = np.uint8(255 * heatmap)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
        heatmap_normalized = heatmap_colored.astype(np.float32) / 255.0

        # Step 2: Denormalize original image
        original = original_image_tensor[0].cpu().numpy()  # (3, 224, 224)
        original = original.transpose(1, 2, 0)  # → (224, 224, 3)

        # Reverse ImageNet normalization
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        original = std * original + mean
        original = np.clip(original, 0, 1)

        # Step 3: Blend (50% heatmap, 50% original)
        overlay = 0.5 * heatmap_normalized + 0.5 * original
        overlay = np.uint8(overlay * 255)

        # Step 4: Convert to PIL
        return Image.fromarray(overlay)

    except Exception as e:
        print(f"⚠️ Overlay error: {str(e)}")
        return create_simple_heatmap(original_image_tensor)


def create_simple_heatmap(image_tensor):
    """
    Fallback: Return original image as heatmap
    """

    try:
        image = image_tensor[0].cpu().numpy()  # (3, 224, 224)
        image = image.transpose(1, 2, 0)  # → (224, 224, 3)

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = std * image + mean
        image = np.clip(image, 0, 1)
        image_uint8 = np.uint8(image * 255)

        return Image.fromarray(image_uint8)

    except:
        return Image.new('RGB', (224, 224), color='gray')
