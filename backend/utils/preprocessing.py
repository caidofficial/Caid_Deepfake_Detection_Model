# preprocessing.py

from PIL import Image
import torch
import torchvision.transforms as transforms
import io

# Define preprocessing pipeline (MUST match training)
val_transforms = transforms.Compose([
    transforms.Resize((224, 224)),  # Resize to 224x224
    transforms.ToTensor(),           # Convert to tensor (0-1 range)
    transforms.Normalize(            # Normalize using ImageNet stats
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def preprocess_image(file_bytes: bytes) -> torch.Tensor:
    """
    Convert uploaded image file → normalized tensor
    """
    if not file_bytes or len(file_bytes) == 0:
        raise ValueError("❌ Image file is empty!")

    try:
        image = Image.open(io.BytesIO(file_bytes)).convert('RGB')
    except Exception as e:
        raise ValueError(f"❌ Invalid image file: {str(e)}")

    # Apply transformations
    image_tensor = val_transforms(image)
    image_tensor = image_tensor.unsqueeze(0)

    return image_tensor
