import os
import logging
import torch

def setup_logger(log_dir, name="train"):
    """
    Sets up a logger that logs to console and a text file.
    """
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, f"{name}.log")
    
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers = [] # clear handlers if any exist
    
    # Formatter
    formatter = logging.Formatter('[%(asctime)s] %(levelname)s: %(message)s', datefmt='%Y-%m-%d %H:%M:%S')
    
    # File Handler
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    
    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    return logger

class CheckpointSaver:
    """
    Saves and loads PyTorch training checkpoints.
    """
    def __init__(self, checkpoint_dir, logger=None):
        self.checkpoint_dir = checkpoint_dir
        self.logger = logger
        os.makedirs(self.checkpoint_dir, exist_ok=True)
        
    def save(self, model, optimizer, epoch, val_iou, is_best=False, filename="latest_model.pth"):
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'val_iou': val_iou
        }
        
        path = os.path.join(self.checkpoint_dir, filename)
        torch.save(checkpoint, path)
        if self.logger:
            self.logger.info(f"Saved checkpoint to {path}")
            
        if is_best:
            best_path = os.path.join(self.checkpoint_dir, "best_model.pth")
            torch.save(checkpoint, best_path)
            if self.logger:
                self.logger.info(f"Saved BEST model checkpoint to {best_path} with Val IoU: {val_iou:.4f}")
                
    def load(self, checkpoint_path, model, optimizer=None):
        if not os.path.exists(checkpoint_path):
            raise FileNotFoundError(f"Checkpoint not found at {checkpoint_path}")
            
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        
        if optimizer and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            
        epoch = checkpoint.get('epoch', 0)
        val_iou = checkpoint.get('val_iou', 0.0)
        
        if self.logger:
            self.logger.info(f"Loaded checkpoint from {checkpoint_path} (epoch {epoch}, Val IoU: {val_iou:.4f})")
            
        return epoch, val_iou
