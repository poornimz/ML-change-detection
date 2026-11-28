import os
import argparse
import random
import yaml
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from dataset.dataloader import get_dataloader
from models.change_detector import get_change_detector
from utils.metrics import MetricTracker
from utils.logger import setup_logger, CheckpointSaver

# 1. Custom Loss Functions
class DiceLoss(nn.Module):
    """
    Dice loss function for binary segmentation.
    """
    def __init__(self, smooth=1e-6):
        super(DiceLoss, self).__init__()
        self.smooth = smooth
        
    def forward(self, logits, targets):
        probs = torch.sigmoid(logits)
        probs = probs.view(-1)
        targets = targets.view(-1)
        
        intersection = (probs * targets).sum()
        dice = (2. * intersection + self.smooth) / (probs.sum() + targets.sum() + self.smooth)
        return 1. - dice

class CompositeLoss(nn.Module):
    """
    Combined BCE and Dice Loss for handling imbalanced classes.
    """
    def __init__(self, bce_weight=1.0, dice_weight=1.0, pos_weight=1.0, device='cuda'):
        super(CompositeLoss, self).__init__()
        self.bce_weight = bce_weight
        self.dice_weight = dice_weight
        
        pos_weight_tensor = torch.tensor([pos_weight], dtype=torch.float32).to(device) if pos_weight > 1 else None
        self.bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight_tensor)
        self.dice = DiceLoss()
        
    def forward(self, logits, targets):
        bce_loss = self.bce(logits, targets)
        dice_loss = self.dice(logits, targets)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss

# 2. Seed setting for reproducibility
def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# 3. Main function
def main():
    parser = argparse.ArgumentParser(description="Multimodal EO-SAR Change Detection Training Pipeline")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config yaml file")
    parser.add_argument("--epochs", type=int, default=None, help="Override training epochs in config")
    parser.add_argument("--batch_size", type=int, default=None, help="Override batch size in config")
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate in config")
    args = parser.parse_args()
    
    # Load config
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
        
    # Overrides
    if args.epochs is not None:
        config['training']['epochs'] = args.epochs
    if args.batch_size is not None:
        config['data']['batch_size'] = args.batch_size
    if args.lr is not None:
        config['training']['lr'] = args.lr
        
    # Setup directories
    checkpoint_dir = config['paths'].get('checkpoint_dir', 'checkpoints')
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    # Logger
    logger = setup_logger(checkpoint_dir, name="train")
    logger.info("Starting GalaxEye Change Detection Training script")
    logger.info(f"Loaded config: {config}")
    
    # Reproducibility
    seed = config.get('seed', 42)
    set_seed(seed)
    logger.info(f"Set random seed: {seed}")
    
    # Hardware config
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Initialize datasets & loaders
    logger.info("Initializing DataLoaders...")
    train_loader = get_dataloader(
        pre_dir=config['paths']['train_pre'],
        post_dir=config['paths']['train_post'],
        target_dir=config['paths']['train_target'],
        img_size=config['data']['img_size'],
        batch_size=config['data']['batch_size'],
        is_train=True,
        num_workers=config['data']['num_workers']
    )
    
    val_loader = get_dataloader(
        pre_dir=config['paths']['val_pre'],
        post_dir=config['paths']['val_post'],
        target_dir=config['paths']['val_target'],
        img_size=config['data']['img_size'],
        batch_size=config['data']['batch_size'],
        is_train=False,
        num_workers=config['data']['num_workers']
    )
    
    logger.info(f"Train batches: {len(train_loader)} (total samples: {len(train_loader.dataset)})")
    logger.info(f"Val batches: {len(val_loader)} (total samples: {len(val_loader.dataset)})")
    
    # Model
    model = get_change_detector(config).to(device)
    
    # Criterion
    criterion = CompositeLoss(
        bce_weight=config['training'].get('bce_weight', 1.0),
        dice_weight=config['training'].get('dice_weight', 1.0),
        pos_weight=config['training'].get('pos_weight', 1.0),
        device=device
    )
    
    # Optimizer & Scheduler
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['lr'],
        weight_decay=config['training'].get('weight_decay', 1.0e-4)
    )
    
    epochs = config['training']['epochs']
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    
    # Checkpoint Saver
    saver = CheckpointSaver(checkpoint_dir, logger=logger)
    
    # Mixed precision scaler
    scaler = torch.cuda.amp.GradScaler() if device.type == 'cuda' else None
    
    # Training Loop
    best_val_iou = 0.0
    
    for epoch in range(1, epochs + 1):
        logger.info(f"\n--- Epoch {epoch}/{epochs} ---")
        
        # 1. Train Step
        model.train()
        train_loss = 0.0
        train_tracker = MetricTracker()
        
        progress_bar = tqdm(train_loader, desc=f"Train Epoch {epoch}")
        optimizer.zero_grad()
        
        for step, batch in enumerate(progress_bar):
            pre = batch['pre'].to(device)
            post = batch['post'].to(device)
            targets = batch['target'].to(device)
            
            # Forward pass with mixed precision
            if scaler:
                with torch.cuda.amp.autocast():
                    logits = model(pre, post)
                    loss = criterion(logits, targets)
                
                # Scale loss & backward
                scaler.scale(loss).backward()
                
                # Gradient Accumulation
                accum_steps = config['training'].get('gradient_accumulation_steps', 1)
                if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad()
            else:
                logits = model(pre, post)
                loss = criterion(logits, targets)
                loss.backward()
                
                accum_steps = config['training'].get('gradient_accumulation_steps', 1)
                if (step + 1) % accum_steps == 0 or (step + 1) == len(train_loader):
                    optimizer.step()
                    optimizer.zero_grad()
                    
            train_loss += loss.item() * pre.size(0)
            train_tracker.update(torch.sigmoid(logits), targets)
            
            progress_bar.set_postfix({'loss': f"{loss.item():.4f}"})
            
        train_loss = train_loss / len(train_loader.dataset)
        train_metrics = train_tracker.get_metrics()
        
        logger.info(f"Train Loss: {train_loss:.4f} | IoU (Change): {train_metrics['iou']:.4f} | F1: {train_metrics['f1_score']:.4f}")
        logger.info(f"Train Precision: {train_metrics['precision']:.4f} | Recall: {train_metrics['recall']:.4f}")
        
        # 2. Validation Step
        model.eval()
        val_loss = 0.0
        val_tracker = MetricTracker()
        
        with torch.no_grad():
            for batch in tqdm(val_loader, desc="Validating"):
                pre = batch['pre'].to(device)
                post = batch['post'].to(device)
                targets = batch['target'].to(device)
                
                if scaler:
                    with torch.cuda.amp.autocast():
                        logits = model(pre, post)
                        loss = criterion(logits, targets)
                else:
                    logits = model(pre, post)
                    loss = criterion(logits, targets)
                    
                val_loss += loss.item() * pre.size(0)
                val_tracker.update(torch.sigmoid(logits), targets)
                
        val_loss = val_loss / len(val_loader.dataset)
        val_metrics = val_tracker.get_metrics()
        val_iou = val_metrics['iou']
        
        logger.info(f"Val Loss: {val_loss:.4f} | IoU (Change): {val_iou:.4f} | F1: {val_metrics['f1_score']:.4f}")
        logger.info(f"Val Precision: {val_metrics['precision']:.4f} | Recall: {val_metrics['recall']:.4f}")
        logger.info(f"Val Confusion Matrix:\n{val_metrics['confusion_matrix']}")
        
        # Step scheduler
        scheduler.step()
        
        # 3. Checkpoint logic
        is_best = val_iou > best_val_iou
        if is_best:
            best_val_iou = val_iou
            
        saver.save(
            model=model,
            optimizer=optimizer,
            epoch=epoch,
            val_iou=val_iou,
            is_best=is_best,
            filename="latest_model.pth"
        )
        
    logger.info(f"\nTraining completed. Best Val IoU achieved: {best_val_iou:.4f}")

if __name__ == "__main__":
    main()
