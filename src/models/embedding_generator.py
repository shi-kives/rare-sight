import timm
import torch.nn as nn


class EmbeddingGenerator(nn.Module):
    def __init__(self, backbone="resnet18", embed_dim=128, pretrained=True):
        super().__init__()
        self.backbone = timm.create_model(
            model_name=backbone,
            pretrained=pretrained,
            num_classes=0,
        )
        backbone_dim = self.backbone.num_features
        self.projection = nn.Sequential(
            nn.Linear(backbone_dim, 256),
            nn.ReLU(),
            nn.Dropout(p=0.1),
            nn.Linear(256, embed_dim),
        )
        self.embed_dim = embed_dim
        print(f"embedding generator: {backbone}: {backbone_dim} -> {embed_dim}")

    def forward(self, x):
        features = self.backbone(x)
        return self.projection(features)

    def train(self, mode=True):
        super().train(mode)
        for module in self.backbone.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.eval()
        return self

    def freeze_backbone(self):
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        print("backbone frozen")

    def unfreeze_last_block(self):
        for attr_name in ["layer4", "blocks"]:
            if hasattr(self.backbone, attr_name):
                block = getattr(self.backbone, attr_name)
                if hasattr(block, "__iter__"):
                    last = list(block)[-1]
                    for parameter in last.parameters():
                        parameter.requires_grad = True
                else:
                    for parameter in block.parameters():
                        parameter.requires_grad = True
                print("unfroze last block: ", attr_name)
                return
        print("couldn't identify last block. unfreezing the entire backbone")
        for parameter in self.backbone.parameters():
            parameter.requires_grad = True

    def get_trainable_params(self):
        return sum(parameter.numel() for parameter in self.parameters() if parameter.requires_grad)
