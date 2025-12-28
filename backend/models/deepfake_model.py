# Class Defination while Training Deepfake Detection Model


# Define Ensemble Model

import torch
import torch.nn as nn
import torchvision.models as models

print("\n" + "="*70)
print("DEFINING ENSEMBLE MODEL")
print("="*70)


class EnsembleDeepfakeDetector(nn.Module):
    """
    Ensemble of 3 pre-trained models for deepfake detection
    Combines: ResNet50, EfficientNet, and DenseNet


    Your trained model (same class from training)

    Why define the class here?
    - So backend can load the model
    - Same structure must be used to load weights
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

        """
        Forward pass: Input image → Features from 3 models → Fusion → Output
        
        Args:
            x: Tensor of shape (batch_size, 3, 224, 224)
        
        Returns:
            output: Tensor of shape (batch_size, 2) with logits for [Real, Fake]
        """

        # Concatenate features
        x_fused = torch.cat([f1, f2, f3], dim=1)

        # Fusion classification
        output = self.fusion(x_fused)

        return output
