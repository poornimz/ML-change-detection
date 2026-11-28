import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class EarlyFusionChangeDetector(nn.Module):
    """
    Early Fusion Change Detection Network.
    Concatenates pre-event (3 channels) and post-event (1 channel) into a 4-channel input.
    """
    def __init__(self, architecture='unet', backbone='resnet34', pretrained=True, classes=1):
        super(EarlyFusionChangeDetector, self).__init__()
        
        # Instantiate model from segmentation_models_pytorch
        if architecture.lower() == 'unet':
            self.model = smp.Unet(
                encoder_name=backbone,
                encoder_weights='imagenet' if pretrained else None,
                in_channels=4,  # EO (3) + SAR (1)
                classes=classes
            )
        elif architecture.lower() == 'unetplusplus':
            self.model = smp.UnetPlusPlus(
                encoder_name=backbone,
                encoder_weights='imagenet' if pretrained else None,
                in_channels=4,
                classes=classes
            )
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
            
    def forward(self, pre, post):
        # Concatenate along channel dimension: shape (B, 4, H, W)
        x = torch.cat([pre, post], dim=1)
        return self.model(x)

class SiameseChangeDetector(nn.Module):
    """
    Siamese Dual-Encoder Change Detection Network.
    Passes pre-event (3 channels) and post-event (replicated to 3 channels) through a shared encoder.
    Fuses the features at each scale using the absolute difference before passing to the decoder.
    """
    def __init__(self, architecture='unet', backbone='resnet34', pretrained=True, classes=1):
        super(SiameseChangeDetector, self).__init__()
        
        # We initialize a base segmentation model to extract the encoder, decoder, and segmentation head
        if architecture.lower() == 'unet':
            base_model = smp.Unet(
                encoder_name=backbone,
                encoder_weights='imagenet' if pretrained else None,
                in_channels=3,
                classes=classes
            )
        elif architecture.lower() == 'unetplusplus':
            base_model = smp.UnetPlusPlus(
                encoder_name=backbone,
                encoder_weights='imagenet' if pretrained else None,
                in_channels=3,
                classes=classes
            )
        else:
            raise ValueError(f"Unsupported architecture: {architecture}")
            
        self.encoder = base_model.encoder
        self.decoder = base_model.decoder
        self.segmentation_head = base_model.segmentation_head
        
    def forward(self, pre, post):
        # Pre-event image shape: (B, 3, H, W)
        # Post-event image shape: (B, 1, H, W) -> replicate to (B, 3, H, W) for 3-channel encoder
        if post.shape[1] == 1:
            post = post.repeat(1, 3, 1, 1)
            
        # Extract features
        features_pre = self.encoder(pre)
        features_post = self.encoder(post)
        
        # Fuse features at each encoder stage by computing their absolute difference: |f_pre - f_post|
        fused_features = []
        for f_pre, f_post in zip(features_pre, features_post):
            fused_features.append(torch.abs(f_pre - f_post))
            
        # Decode the fused features
        decoder_output = self.decoder(*fused_features)
        
        # Classification head
        logits = self.segmentation_head(decoder_output)
        return logits

def get_change_detector(config):
    """
    Factory function to create a change detector based on config dictionary.
    """
    fusion_type = config['model'].get('fusion', 'early').lower()
    arch = config['model'].get('architecture', 'unet')
    backbone = config['model'].get('backbone', 'resnet34')
    pretrained = config['model'].get('pretrained', True)
    classes = config['model'].get('classes', 1)
    
    if fusion_type == 'early':
        model = EarlyFusionChangeDetector(
            architecture=arch,
            backbone=backbone,
            pretrained=pretrained,
            classes=classes
        )
        print(f"Initialized EarlyFusionChangeDetector ({arch.upper()} + {backbone})")
    elif fusion_type == 'siamese':
        model = SiameseChangeDetector(
            architecture=arch,
            backbone=backbone,
            pretrained=pretrained,
            classes=classes
        )
        print(f"Initialized SiameseChangeDetector ({arch.upper()} + {backbone})")
    else:
        raise ValueError(f"Unsupported fusion type: {fusion_type}")
        
    return model
