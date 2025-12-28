from pathlib import Path
import base64
import cv2
import numpy as np
import torchvision.transforms as transforms
import torchvision.models as models
import torch.nn as nn
import torch
import io
from PIL import Image
from fastapi.middleware.cors import CORSMiddleware
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'


# ============================================
# YOUR EXACT MODEL ARCHITECTURE
# ============================================

class EnsembleDeepfakeDetector(nn.Module):
    """
    Ensemble of 3 pre-trained models for deepfake detection
    Combines: ResNet50, EfficientNet, and DenseNet
    """

    def __init__(self):
        super(EnsembleDeepfakeDetector, self).__init__()

        # Model 1: ResNet50
        self.resnet50 = models.resnet50(pretrained=True)
        self.resnet50.fc = nn.Linear(2048, 256)

        # Model 2: EfficientNet
        self.efficientnet = models.efficientnet_b0(pretrained=True)
        self.efficientnet.classifier[1] = nn.Linear(1280, 256)

        # Model 3: DenseNet
        self.densenet = models.densenet121(pretrained=True)
        self.densenet.classifier = nn.Linear(1024, 256)

        # Fusion layers
        self.fusion = nn.Sequential(
            nn.Linear(256 * 3, 512),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 2)  # Binary: Real or Fake
        )

    def forward(self, x):
        # Get features from each model
        f1 = self.resnet50(x)
        f2 = self.efficientnet(x)
        f3 = self.densenet(x)

        # Concatenate features
        x_fused = torch.cat([f1, f2, f3], dim=1)

        # Fusion classification
        output = self.fusion(x_fused)

        return output


# ============================================
# CONFIGURATION
# ============================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = Path(__file__).parent / "models" / "best_model.pth"

print(f"🔍 Looking for model at: {MODEL_PATH}")
print(f"✅ Model exists: {MODEL_PATH.exists()}")
print(f"📍 Using device: {DEVICE}")

# ============================================
# LOAD MODEL
# ============================================


def load_model(model_path, device):
    """Load your ensemble model"""
    try:
        print("🔄 Loading EnsembleDeepfakeDetector...")

        # Create model instance
        model = EnsembleDeepfakeDetector()

        # Load weights
        checkpoint = torch.load(model_path, map_location=device)

        # Handle different checkpoint formats
        if isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            model.load_state_dict(checkpoint['state_dict'])
        elif isinstance(checkpoint, dict):
            model.load_state_dict(checkpoint)
        else:
            # It's already a model object
            return checkpoint.to(device).eval()

        model = model.to(device)
        model.eval()
        print("✅ Model loaded successfully!")
        return model

    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None


MODEL = load_model(MODEL_PATH, DEVICE)
GRADCAM = None

# ============================================
# PREPROCESSING
# ============================================


def preprocess_image(image_pil):
    """Convert PIL image to normalized tensor"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    return transform(image_pil).unsqueeze(0)


# ============================================
# GRAD-CAM HEATMAP GENERATION (REAL VERSION)
# ============================================

class GradCAM:
    """Compute Grad-CAM for visualization"""

    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None
        self.activations = None

        # Register hooks
        self.target_layer.register_forward_hook(self.save_activation)
        self.target_layer.register_backward_hook(self.save_gradient)

    def save_activation(self, module, input, output):
        """Save activation during forward pass"""
        self.activations = output.detach()

    def save_gradient(self, module, grad_input, grad_output):
        """Save gradients during backward pass"""
        self.gradients = grad_output[0].detach()

    def generate_heatmap(self, input_tensor, class_idx):
        """Generate Grad-CAM heatmap"""
        # Forward pass
        output = self.model(input_tensor)

        # Zero gradients
        self.model.zero_grad()

        # Backward pass
        target_score = output[0, class_idx]
        target_score.backward()

        # Compute Grad-CAM
        if self.gradients is None or self.activations is None:
            return None

        weights = torch.mean(self.gradients, dim=[2, 3], keepdim=True)
        cam = torch.mean(weights * self.activations, dim=1, keepdim=True)
        cam = torch.nn.functional.relu(cam)

        # Normalize
        cam_min = cam.min()
        cam_max = cam.max()
        if cam_max - cam_min > 0:
            cam = (cam - cam_min) / (cam_max - cam_min)

        return cam.squeeze().detach().cpu().numpy()


def create_gradcam_heatmap(image_tensor, model, device, pred_class):
    """
    Create REAL Grad-CAM heatmap showing where model focused
    """
    try:
        print(f"🔥 Creating Grad-CAM heatmap for class {pred_class}...")

        # Get ResNet50 layer for Grad-CAM
        target_layer = model.resnet50.layer4[2].conv3
        grad_cam = GradCAM(model, target_layer)

        # Generate CAM
        image_tensor_grad = image_tensor.clone().to(device).requires_grad_(True)

        with torch.enable_grad():
            heatmap = grad_cam.generate_heatmap(image_tensor_grad, pred_class)

        if heatmap is None:
            print("⚠️ Grad-CAM returned None, using fallback")
            return create_fallback_heatmap(image_tensor)

        print(f"✅ Grad-CAM generated: shape {heatmap.shape}")

        # Resize to 224x224
        heatmap_resized = cv2.resize(heatmap, (224, 224))
        heatmap_uint8 = np.uint8(255 * heatmap_resized)

        # Apply colormap (TURBO: Blue→Green→Red for better visualization)
        heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_TURBO)
        heatmap_rgb = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)

        print(f"✅ Colormap applied")

        # Denormalize original image
        image = image_tensor[0].cpu().numpy()
        image = image.transpose(1, 2, 0)
        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = std * image + mean
        image = np.clip(image, 0, 1)
        image_uint8 = np.uint8(image * 255)

        # Blend: 50% heatmap, 50% original (shows both features AND image)
        heatmap_norm = heatmap_rgb.astype(np.float32) / 255.0
        image_norm = image_uint8.astype(np.float32) / 255.0

        blended = 0.5 * heatmap_norm + 0.5 * image_norm
        blended_uint8 = np.uint8(np.clip(blended * 255, 0, 255))

        result_image = Image.fromarray(blended_uint8)
        print(f"✅ Grad-CAM heatmap created successfully!")

        return result_image

    except Exception as e:
        print(f"⚠️ Grad-CAM error: {str(e)}")
        import traceback
        traceback.print_exc()
        return create_fallback_heatmap(image_tensor)


def create_fallback_heatmap(image_tensor):
    """Fallback: return original image"""
    try:
        print("⚠️ Using fallback heatmap (original image)")

        image = image_tensor[0].cpu().numpy()
        image = image.transpose(1, 2, 0)

        mean = np.array([0.485, 0.456, 0.406])
        std = np.array([0.229, 0.224, 0.225])
        image = std * image + mean
        image = np.clip(image, 0, 1)
        image_uint8 = np.uint8(image * 255)

        return Image.fromarray(image_uint8)
    except Exception as e:
        print(f"❌ Fallback error: {str(e)}")
        return Image.new('RGB', (224, 224), color=(128, 128, 128))


# ============================================
# INFERENCE
# ============================================

def run_inference(image_tensor, model, device):
    """
    Run model inference and generate Grad-CAM heatmap
    Returns JSON-serializable dictionary
    """
    try:
        print("🔄 Running inference...")
        model.eval()

        # Prediction (no gradients)
        with torch.no_grad():
            outputs = model(image_tensor.to(device))

        # Get probabilities
        probs = torch.softmax(outputs, dim=1)
        prob_real = probs[0, 0].item()
        prob_fake = probs[0, 1].item()

        pred_class = 1 if prob_fake > prob_real else 0
        confidence = max(prob_real, prob_fake)

        print(
            f"✅ Prediction: {'FAKE' if pred_class == 1 else 'REAL'} ({confidence:.4f})")

        # Generate Grad-CAM heatmap
        print("🎨 Generating Grad-CAM visualization...")
        heatmap_image = create_gradcam_heatmap(
            image_tensor, model, device, pred_class)

        # Convert to base64
        buffer = io.BytesIO()
        heatmap_image.save(buffer, format="JPEG", quality=85)
        buffer.seek(0)
        heatmap_bytes = buffer.getvalue()
        heatmap_base64 = base64.b64encode(heatmap_bytes).decode('utf-8')

        print(f"✅ Heatmap encoded: {len(heatmap_base64)} chars")

        # Create response
        response = {
            "label": "FAKE" if pred_class == 1 else "REAL",
            "confidence": float(confidence),
            "confidence_real": float(prob_real),
            "confidence_fake": float(prob_fake),
            "heatmap_url": f"data:image/jpeg;base64,{heatmap_base64}"
        }

        print(
            f"✅ Response ready. Heatmap URL present: {bool(response['heatmap_url'])}")

        return response

    except Exception as e:
        print(f"❌ Inference error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise


# ============================================
# FASTAPI APP
# ============================================

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def read_root():
    """Health check endpoint"""
    return {
        "message": "Deepfake Detection API is running",
        "device": str(DEVICE),
        "model": "EnsembleDeepfakeDetector",
        "model_loaded": MODEL is not None
    }


@app.post("/predict")
async def predict(image: UploadFile = File(...)):
    """
    Predict if image is deepfake or real with Grad-CAM visualization

    Returns JSON with:
    - label: "REAL" or "FAKE"
    - confidence: 0-1 score
    - confidence_real: probability of real
    - confidence_fake: probability of fake
    - heatmap_url: Grad-CAM visualization (shows WHERE model focused)
    """
    try:
        if MODEL is None:
            raise HTTPException(status_code=500, detail="Model not loaded")

        print(f"📸 Processing image: {image.filename}")

        # Read and preprocess
        image_data = await image.read()
        image_pil = Image.open(io.BytesIO(image_data))
        image_tensor = preprocess_image(image_pil)

        print(f"✅ Image loaded: {image_pil.size}")

        # Run inference
        result = run_inference(image_tensor, MODEL, DEVICE)

        # Return as JSON
        print(f"📤 Sending JSON response...")
        return JSONResponse(content=result, status_code=200)

    except Exception as e:
        print(f"❌ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
