import numpy as np

class MetricTracker:
    """
    Tracks and accumulates binary change detection metrics across steps.
    Computes global pixel-level metrics to avoid biases from batch-wise averaging.
    """
    def __init__(self):
        self.reset()
        
    def reset(self):
        self.tp = 0.0
        self.fp = 0.0
        self.fn = 0.0
        self.tn = 0.0
        
    def update(self, preds, targets, threshold=0.5):
        """
        Updates confusion matrix counts.
        Args:
            preds: Predicted probabilities or logits (Tensor or NumPy array)
            targets: Binary ground truth labels (Tensor or NumPy array)
            threshold: Value to binarize predictions
        """
        # Convert to numpy arrays if they are PyTorch tensors
        if hasattr(preds, 'detach'):
            preds = preds.detach().cpu().numpy()
        if hasattr(targets, 'detach'):
            targets = targets.detach().cpu().numpy()
            
        # Binarize predictions
        preds_bin = (preds >= threshold).astype(np.uint8)
        targets_bin = (targets >= threshold).astype(np.uint8)
        
        # Calculate TP, FP, FN, TN
        tp = np.sum((preds_bin == 1) & (targets_bin == 1))
        fp = np.sum((preds_bin == 1) & (targets_bin == 0))
        fn = np.sum((preds_bin == 0) & (targets_bin == 1))
        tn = np.sum((preds_bin == 0) & (targets_bin == 0))
        
        self.tp += float(tp)
        self.fp += float(fp)
        self.fn += float(fn)
        self.tn += float(tn)
        
    def get_metrics(self):
        """
        Computes precision, recall, f1, and IoU on Class 1 (Change).
        Returns a dict of metrics.
        """
        eps = 1e-8
        
        precision = self.tp / (self.tp + self.fp + eps)
        recall = self.tp / (self.tp + self.fn + eps)
        f1 = 2 * (precision * recall) / (precision + recall + eps)
        iou = self.tp / (self.tp + self.fp + self.fn + eps)
        
        conf_matrix = np.array([
            [int(self.tn), int(self.fp)],
            [int(self.fn), int(self.tp)]
        ], dtype=np.int64)
        
        return {
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'iou': iou,
            'confusion_matrix': conf_matrix,
            'tp': int(self.tp),
            'fp': int(self.fp),
            'fn': int(self.fn),
            'tn': int(self.tn)
        }
