import torch
import torch.nn as nn
import torchvision.models as models

NUM_AGE_CLASSES = 8
NUM_GENDER_CLASSES = 2
IMG_SIZE = 227


class AdienceCNN(nn.Module):
    def __init__(self, task="both"):
        super().__init__()
        self.task = task

        self.features = nn.Sequential(
            nn.Conv2d(3, 96, kernel_size=7, stride=4),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.BatchNorm2d(96),

            nn.Conv2d(96, 256, kernel_size=5, stride=1, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.BatchNorm2d(256),

            nn.Conv2d(256, 384, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )

        self._flat_size = self._get_flat_size()

        self.fc = nn.Sequential(
            nn.Linear(self._flat_size, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )

        if task in ("gender", "both"):
            self.gender_head = nn.Linear(512, NUM_GENDER_CLASSES)
        if task in ("age", "both"):
            self.age_head = nn.Linear(512, NUM_AGE_CLASSES)

    def _get_flat_size(self):
        x = torch.zeros(1, 3, IMG_SIZE, IMG_SIZE)
        return self.features(x).view(1, -1).size(1)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        out = {}
        if self.task in ("gender", "both"):
            out["gender"] = self.gender_head(x)
        if self.task in ("age", "both"):
            out["age"] = self.age_head(x)
        return out


class MobileNetMultiTask(nn.Module):
    def __init__(self, task="both", pretrained=True):
        super().__init__()
        self.task = task

        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        backbone = models.mobilenet_v2(weights=weights)
        self.features = backbone.features
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        for param in self.features.parameters():
            param.requires_grad = False

        self.classifier = nn.Sequential(
            nn.Linear(1280, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
        )

        if task in ("gender", "both"):
            self.gender_head = nn.Linear(256, NUM_GENDER_CLASSES)
        if task in ("age", "both"):
            self.age_head = nn.Linear(256, NUM_AGE_CLASSES)

    def unfreeze_backbone(self, from_layer=14):
        for i, layer in enumerate(self.features):
            if i >= from_layer:
                for param in layer.parameters():
                    param.requires_grad = True
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        print(f"[INFO] Unfroze backbone from layer {from_layer}. Trainable params: {trainable:,}")

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        out = {}
        if self.task in ("gender", "both"):
            out["gender"] = self.gender_head(x)
        if self.task in ("age", "both"):
            out["age"] = self.age_head(x)
        return out


def build_model(architecture="mobilenet", task="both", device="cuda"):
    if architecture == "cnn":
        print("[INFO] Building custom CNN...")
        model = AdienceCNN(task=task)
    elif architecture == "mobilenet":
        print("[INFO] Building MobileNetV2 transfer learning model...")
        model = MobileNetMultiTask(task=task, pretrained=True)
    else:
        raise ValueError(f"Unknown architecture: {architecture}")

    model = model.to(device)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[INFO] Total params: {total:,} | Trainable: {trainable:,}")
    return model
