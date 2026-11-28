import os
import argparse
import yaml
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')  # Headless backend
import matplotlib.pyplot as plt
from tqdm import tqdm

from dataset.dataloader import get_dataloader
from models.change_detector import get_change_detector
from utils.metrics import MetricTracker
from utils.logger import setup_logger, CheckpointSaver

def plot_confusion_matrix(cm, classes, output_path, title='Confusion Matrix'):
    """
    Plots the confusion matrix and saves it as an image.
    """
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, interpolation='nearest', cmap=plt.cm.Blues)
    plt.title(title, fontsize=14)
    plt.colorbar()
    tick_marks = np.arange(len(classes))
    plt.xticks(tick_marks, classes, rotation=45)
    plt.yticks(tick_marks, classes)

    # Labeling inside cells
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, format(cm[i, j], 'd'),
                     horizontalalignment="center",
                     color="white" if cm[i, j] > thresh else "black",
                     fontsize=12)

    plt.ylabel('True label', fontsize=12)
    plt.xlabel('Predicted label', fontsize=12)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()

def save_visual_plot(pre_np, post_np, target_np, pred_np, iou_score, filename, save_path):
    """
    Saves a qualitative visual comparison plot containing:
    1. Pre-event image (RGB)
    2. Post-event image (SAR backscatter, grayscale)
    3. Ground Truth Mask (binary)
    4. Predicted Mask (binary)
    """
    # pre_np: (3, H, W) -> transpose to (H, W, 3)
    pre_img = np.transpose(pre_np, (1, 2, 0))
    # post_np: (1, H, W) -> shape (H, W)
    post_img = post_np[0]
    # target_np: (1, H, W) -> shape (H, W)
    target_img = target_np[0]
    # pred_np: (1, H, W) -> shape (H, W)
    pred_img = pred_np[0]

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    
    # 1. Pre-event image
    axes[0].imshow(pre_img)
    axes[0].set_title("Pre-Event EO (RGB)", fontsize=12)
    axes[0].axis('off')
    
    # 2. Post-event image
    axes[1].imshow(post_img, cmap='gray')
    axes[1].set_title("Post-Event SAR", fontsize=12)
    axes[1].axis('off')
    
    # 3. Ground Truth Mask
    axes[2].imshow(target_img, cmap='inferno')
    axes[2].set_title("Ground Truth Mask", fontsize=12)
    axes[2].axis('off')
    
    # 4. Predicted Mask
    axes[3].imshow(pred_img, cmap='inferno')
    axes[3].set_title(f"Predicted Mask", fontsize=12)
    axes[3].axis('off')
    
    plt.suptitle(f"Sample: {filename} | IoU: {iou_score:.4f}", fontsize=14, y=0.98)
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()

def main():
    parser = argparse.ArgumentParser(description="Standalone Evaluation and Visualization Script")
    parser.add_argument("--data_path", type=str, required=True, help="Path to test split directory (contains pre-event, post-event, target)")
    parser.add_argument("--weights", type=str, required=True, help="Path to checkpoint .pth file")
    parser.add_argument("--config", type=str, default="configs/config.yaml", help="Path to config file for model structure")
    parser.add_argument("--output_dir", type=str, default="eval_results", help="Directory to save evaluation results and plots")
    parser.add_argument("--threshold", type=float, default=0.5, help="Binarization threshold for prediction")
    args = parser.parse_args()

    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)

    # Setup directories
    os.makedirs(args.output_dir, exist_ok=True)
    logger = setup_logger(args.output_dir, name="eval")
    logger.info("Starting GalaxEye Change Detection Evaluation script")
    logger.info(f"Test data directory: {args.data_path}")
    logger.info(f"Model weight checkpoint: {args.weights}")

    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Resolve paths for test loaders
    pre_dir = os.path.join(args.data_path, "pre-event")
    post_dir = os.path.join(args.data_path, "post-event")
    target_dir = os.path.join(args.data_path, "target")

    logger.info("Initializing Test DataLoader...")
    # Use batch_size=1 to compute sample-wise IoU scores and map individual visual plots
    test_loader = get_dataloader(
        pre_dir=pre_dir,
        post_dir=post_dir,
        target_dir=target_dir,
        img_size=config['data']['img_size'],
        batch_size=1,
        is_train=False,
        num_workers=config['data']['num_workers']
    )
    logger.info(f"Total test samples: {len(test_loader)}")

    # Instantiate model and load weights
    model = get_change_detector(config).to(device)
    
    # Load weights
    checkpoint = torch.load(args.weights, map_location=device)
    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        epoch = checkpoint.get('epoch', 'N/A')
        best_val_iou = checkpoint.get('val_iou', 0.0)
        logger.info(f"Loaded model weights from checkpoint. (Epoch: {epoch}, Validation IoU: {best_val_iou:.4f})")
    else:
        model.load_state_dict(checkpoint)
        logger.info("Loaded raw model state dict from checkpoint.")

    model.eval()
    
    # Accumulate evaluation metrics
    eval_tracker = MetricTracker()
    sample_scores = []  # Store tuples of (filename, iou, pre, post, target, pred)
    
    # Retrieve base filenames for test loader mapping
    dataset_pre_files = test_loader.dataset.pre_files

    with torch.no_grad():
        for idx, batch in enumerate(tqdm(test_loader, desc="Evaluating Test Set")):
            pre = batch['pre'].to(device)
            post = batch['post'].to(device)
            targets = batch['target'].to(device)
            
            # Forward pass
            logits = model(pre, post)
            preds = torch.sigmoid(logits)
            
            # Update global trackers
            eval_tracker.update(preds, targets, threshold=args.threshold)
            
            # Calculate sample-wise IoU
            pred_np = (preds.cpu().numpy() >= args.threshold).astype(np.uint8)[0]  # shape: (1, H, W)
            target_np = targets.cpu().numpy().astype(np.uint8)[0]                  # shape: (1, H, W)
            
            tp = np.sum((pred_np == 1) & (target_np == 1))
            fp = np.sum((pred_np == 1) & (target_np == 0))
            fn = np.sum((pred_np == 0) & (target_np == 1))
            
            union = tp + fp + fn
            sample_iou = tp / (union + 1e-8) if union > 0 else (1.0 if np.sum(target_np) == 0 else 0.0)
            
            # Store inputs/outputs for visual validation
            filename = os.path.basename(dataset_pre_files[idx])
            sample_scores.append({
                'filename': filename,
                'iou': sample_iou,
                'pre': batch['pre'].numpy()[0],
                'post': batch['post'].numpy()[0],
                'target': target_np,
                'pred': pred_np
            })

    # Compute final consolidated metrics
    metrics = eval_tracker.get_metrics()
    
    # Log metrics
    logger.info("\n================ EVALUATION SUMMARY ================")
    logger.info(f"Test IoU (Change): {metrics['iou']:.4f}")
    logger.info(f"Test F1-Score:     {metrics['f1_score']:.4f}")
    logger.info(f"Test Precision:    {metrics['precision']:.4f}")
    logger.info(f"Test Recall:       {metrics['recall']:.4f}")
    logger.info(f"Confusion Matrix:\n{metrics['confusion_matrix']}")
    logger.info("====================================================")

    # Save Confusion Matrix plot
    cm_path = os.path.join(args.output_dir, "confusion_matrix.png")
    plot_confusion_matrix(metrics['confusion_matrix'], classes=["No-Change", "Change"], output_path=cm_path)
    logger.info(f"Saved confusion matrix plot to {cm_path}")

    # Generate success and failure modes
    # Sort samples based on IoU score
    sample_scores = sorted(sample_scores, key=lambda x: x['iou'])
    
    # 3 Failure modes (lowest IoUs)
    failure_modes = sample_scores[:3]
    # 3 Success modes (highest IoUs)
    success_modes = sample_scores[-3:]
    
    logger.info("Generating qualitative visual plots...")
    
    # Save Failure Modes
    for i, sample in enumerate(failure_modes):
        save_name = f"failure_mode_{i+1}_{sample['filename'].replace('.tif', '.png')}"
        save_path = os.path.join(args.output_dir, save_name)
        save_visual_plot(
            pre_np=sample['pre'],
            post_np=sample['post'],
            target_np=sample['target'],
            pred_np=sample['pred'],
            iou_score=sample['iou'],
            filename=sample['filename'],
            save_path=save_path
        )
        logger.info(f"Saved Failure Mode visual comparison: {save_path} (IoU: {sample['iou']:.4f})")

    # Save Success Modes (reverse list to show highest first)
    for i, sample in enumerate(reversed(success_modes)):
        save_name = f"success_mode_{i+1}_{sample['filename'].replace('.tif', '.png')}"
        save_path = os.path.join(args.output_dir, save_name)
        save_visual_plot(
            pre_np=sample['pre'],
            post_np=sample['post'],
            target_np=sample['target'],
            pred_np=sample['pred'],
            iou_score=sample['iou'],
            filename=sample['filename'],
            save_path=save_path
        )
        logger.info(f"Saved Success Mode visual comparison: {save_path} (IoU: {sample['iou']:.4f})")

    logger.info("Evaluation pipeline execution finished successfully.")

if __name__ == "__main__":
    main()
