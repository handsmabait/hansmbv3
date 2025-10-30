import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import numpy as np
import time
from tqdm import tqdm
import os
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import io

# Import segmentation model
from mobilevitv3_seg import MobileViTv3SegSkipConnections


class SegmentationDataset(Dataset):
    """Dataset for segmentation (images + masks)"""
    def __init__(self, image_paths, mask_paths, transform=None, img_size=512):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform
        self.img_size = img_size
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        # Load image
        image = Image.open(self.image_paths[idx]).convert('RGB')
        image = image.resize((self.img_size, self.img_size))
        
        # Load mask and convert to binary class indices (0 or 1)
        mask = Image.open(self.mask_paths[idx]).convert('L')  # Ensure grayscale
        mask = mask.resize((self.img_size, self.img_size), Image.NEAREST)
        mask = np.array(mask, dtype=np.int64)
        
        # Convert 0-255 grayscale to binary classes
        # 0 = background (no crack), 1 = crack
        mask = (mask > 127).astype(np.int64)  # Values >127 → 1 (crack), ≤127 → 0 (background)
        
        # Apply transforms to image
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.from_numpy(np.array(image)).permute(2, 0, 1).float() / 255.0
        
        mask = torch.from_numpy(mask).long()
        
        return image, mask


from torch.utils.tensorboard import SummaryWriter
import torchvision

class SegmentationTrainer:
    """Training class for Segmentation with Advanced Metrics"""
    
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, 
                 scheduler, device, num_classes, save_dir='checkpoints', log_dir='runs',
                 class_names=None):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.num_classes = num_classes
        self.save_dir = save_dir
        self.class_names = class_names if class_names else [f'Class_{i}' for i in range(num_classes)]
        
        os.makedirs(save_dir, exist_ok=True)
        
        self.best_iou = 0.0
        self.best_f1 = 0.0
        
        # Add TensorBoard writer
        self.writer = SummaryWriter(log_dir=log_dir)
        self.global_step = 0
    
    def calculate_iou(self, pred, target, num_classes):
        """Calculate mean IoU and per-class IoU"""
        ious = []
        pred = pred.view(-1)
        target = target.view(-1)
        
        per_class_iou = {}
        for cls in range(num_classes):
            pred_inds = pred == cls
            target_inds = target == cls
            intersection = (pred_inds & target_inds).sum().float()
            union = (pred_inds | target_inds).sum().float()
            
            if union == 0:
                iou_val = float('nan')
            else:
                iou_val = (intersection / union).item()
            
            ious.append(iou_val)
            per_class_iou[self.class_names[cls]] = iou_val
        
        # Return mean IoU (ignoring NaN) and per-class IoU
        valid_ious = [iou for iou in ious if not np.isnan(iou)]
        mean_iou = np.mean(valid_ious) if valid_ious else 0.0
        
        return mean_iou, per_class_iou
    
    def calculate_metrics(self, pred, target):
        """Calculate precision, recall, F1-score"""
        pred_np = pred.cpu().numpy().flatten()
        target_np = target.cpu().numpy().flatten()
        
        # Calculate per-class metrics
        precision, recall, f1, support = precision_recall_fscore_support(
            target_np, pred_np, average=None, zero_division=0
        )
        
        # Calculate weighted average
        precision_avg, recall_avg, f1_avg, _ = precision_recall_fscore_support(
            target_np, pred_np, average='weighted', zero_division=0
        )
        
        metrics = {
            'precision': precision_avg,
            'recall': recall_avg,
            'f1': f1_avg,
            'per_class': {
                self.class_names[i]: {
                    'precision': precision[i],
                    'recall': recall[i],
                    'f1': f1[i],
                    'support': support[i]
                }
                for i in range(len(precision))
            }
        }
        
        return metrics
    
    def calculate_confusion_matrix(self, pred, target):
        """Calculate confusion matrix"""
        pred_np = pred.cpu().numpy().flatten()
        target_np = target.cpu().numpy().flatten()
        
        cm = confusion_matrix(target_np, pred_np, labels=list(range(self.num_classes)))
        return cm
    
    def plot_confusion_matrix(self, cm, epoch, phase='val'):
        """Plot and save confusion matrix"""
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                    xticklabels=self.class_names,
                    yticklabels=self.class_names,
                    cbar_kws={'label': 'Count'})
        plt.title(f'Confusion Matrix - Epoch {epoch} ({phase.upper()})', 
                  fontsize=16, fontweight='bold')
        plt.ylabel('True Label', fontsize=12, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
        plt.tight_layout()
        
        # Save to file
        cm_path = os.path.join(self.save_dir, f'confusion_matrix_epoch_{epoch}_{phase}.png')
        plt.savefig(cm_path, dpi=150, bbox_inches='tight')
        
        # Log to TensorBoard - use buffer method
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        img_array = np.array(img)
        img_tensor = torch.from_numpy(img_array).permute(2, 0, 1)
        self.writer.add_image(f'{phase.capitalize()}/ConfusionMatrix', img_tensor, epoch)
        buf.close()
        
        plt.close()
    
    def visualize_predictions(self, images, masks, outputs, num_samples=4):
        """Create visualization of predictions"""
        num_samples = min(num_samples, images.size(0))
        
        # Get predictions
        preds = outputs.argmax(dim=1)  # [B, H, W]
        
        # Prepare images for visualization
        vis_images = []
        for i in range(num_samples):
            img = images[i].cpu()
            mask = masks[i].cpu().float()
            pred = preds[i].cpu().float()
            
            # Normalize mask and pred to [0, 1]
            if self.num_classes > 1:
                mask = mask / (self.num_classes - 1)
                pred = pred / (self.num_classes - 1)
            
            # Stack: [original, ground truth, prediction]
            vis = torch.stack([img, mask.unsqueeze(0).repeat(3, 1, 1), 
                              pred.unsqueeze(0).repeat(3, 1, 1)], dim=0)
            vis_images.append(vis)
        
        # Create grid
        vis_grid = torch.cat(vis_images, dim=0)
        grid = torchvision.utils.make_grid(vis_grid, nrow=3, padding=2)
        
        return grid
    
    def train_one_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()
        
        running_loss = 0.0
        running_iou = 0.0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')
        
        for batch_idx, (images, masks) in enumerate(pbar):
            images = images.to(self.device)
            masks = masks.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, masks)
            
            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            
            # Calculate metrics
            with torch.no_grad():
                predicted = outputs.argmax(dim=1)
                iou, _ = self.calculate_iou(predicted, masks, self.num_classes)
            
            running_loss += loss.item()
            running_iou += iou
            
            # Log to TensorBoard every 10 batches
            if batch_idx % 10 == 0:
                self.writer.add_scalar('Train/Loss_step', loss.item(), self.global_step)
                self.writer.add_scalar('Train/IoU_step', iou, self.global_step)
            
            # Visualize predictions every 50 batches
            if batch_idx % 50 == 0:
                with torch.no_grad():
                    vis_grid = self.visualize_predictions(images, masks, outputs)
                    self.writer.add_image('Train/Predictions', vis_grid, self.global_step)
            
            self.global_step += 1
            
            # Update progress bar
            pbar.set_postfix({
                'loss': f'{running_loss/(batch_idx+1):.3f}',
                'mIoU': f'{running_iou/(batch_idx+1):.3f}'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_iou = running_iou / len(self.train_loader)
        
        return epoch_loss, epoch_iou
    
    def validate(self, epoch):
        """Validate the model with comprehensive metrics"""
        self.model.eval()
        
        running_loss = 0.0
        running_iou = 0.0
        
        all_preds = []
        all_targets = []
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch} [Val]')
        
        first_batch_saved = False
        
        with torch.no_grad():
            for batch_idx, (images, masks) in enumerate(pbar):
                images = images.to(self.device)
                masks = masks.to(self.device)
                
                outputs = self.model(images)
                loss = self.criterion(outputs, masks)
                
                predicted = outputs.argmax(dim=1)
                iou, per_class_iou = self.calculate_iou(predicted, masks, self.num_classes)
                
                running_loss += loss.item()
                running_iou += iou
                
                # Collect predictions for confusion matrix
                all_preds.append(predicted.cpu())
                all_targets.append(masks.cpu())
                
                # Visualize first batch
                if not first_batch_saved:
                    vis_grid = self.visualize_predictions(images, masks, outputs)
                    self.writer.add_image('Val/Predictions', vis_grid, epoch)
                    first_batch_saved = True
                
                pbar.set_postfix({
                    'loss': f'{running_loss/(batch_idx+1):.3f}',
                    'mIoU': f'{running_iou/(batch_idx+1):.3f}'
                })
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_iou = running_iou / len(self.val_loader)
        
        # Calculate comprehensive metrics
        all_preds = torch.cat(all_preds, dim=0)
        all_targets = torch.cat(all_targets, dim=0)
        
        # Confusion matrix
        cm = self.calculate_confusion_matrix(all_preds, all_targets)
        self.plot_confusion_matrix(cm, epoch, 'val')
        
        # Precision, Recall, F1
        metrics = self.calculate_metrics(all_preds, all_targets)
        
        # Per-class IoU
        _, per_class_iou = self.calculate_iou(all_preds, all_targets, self.num_classes)
        
        # Log metrics to TensorBoard
        self.writer.add_scalar('Val/Precision', metrics['precision'], epoch)
        self.writer.add_scalar('Val/Recall', metrics['recall'], epoch)
        self.writer.add_scalar('Val/F1-Score', metrics['f1'], epoch)
        
        # Log per-class metrics
        for class_name in self.class_names:
            if class_name in metrics['per_class']:
                self.writer.add_scalar(f'Val/Precision_{class_name}', 
                                      metrics['per_class'][class_name]['precision'], epoch)
                self.writer.add_scalar(f'Val/Recall_{class_name}', 
                                      metrics['per_class'][class_name]['recall'], epoch)
                self.writer.add_scalar(f'Val/F1_{class_name}', 
                                      metrics['per_class'][class_name]['f1'], epoch)
            
            if class_name in per_class_iou and not np.isnan(per_class_iou[class_name]):
                self.writer.add_scalar(f'Val/IoU_{class_name}', 
                                      per_class_iou[class_name], epoch)
        
        return epoch_loss, epoch_iou, metrics, per_class_iou
    
    def save_checkpoint(self, epoch, val_iou, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'val_iou': val_iou,
            'best_iou': self.best_iou
        }
        
        path = os.path.join(self.save_dir, 'last_checkpoint.pth')
        torch.save(checkpoint, path)
        
        if is_best:
            path = os.path.join(self.save_dir, 'best_checkpoint.pth')
            torch.save(checkpoint, path)
            print(f'✓ New best model saved! mIoU: {val_iou:.4f}')
    
    def train(self, num_epochs):
        """Full training loop"""
        print(f'Starting training for {num_epochs} epochs...')
        print(f'Device: {self.device}')
        print(f'Number of classes: {self.num_classes}')
        print(f'Class names: {self.class_names}')
        print(f'TensorBoard logs: {self.writer.log_dir}')
        print('-' * 60)
        
        for epoch in range(1, num_epochs + 1):
            start_time = time.time()
            
            # Train
            train_loss, train_iou = self.train_one_epoch(epoch)
            
            # Validate
            val_loss, val_iou, val_metrics, per_class_iou = self.validate(epoch)
            
            # Log epoch metrics to TensorBoard
            self.writer.add_scalar('Epoch/Train_Loss', train_loss, epoch)
            self.writer.add_scalar('Epoch/Train_IoU', train_iou, epoch)
            self.writer.add_scalar('Epoch/Val_Loss', val_loss, epoch)
            self.writer.add_scalar('Epoch/Val_IoU', val_iou, epoch)
            self.writer.add_scalar('Epoch/Learning_Rate', 
                                  self.optimizer.param_groups[0]['lr'], epoch)
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
            
            # Save checkpoint
            is_best = val_iou > self.best_iou
            if is_best:
                self.best_iou = val_iou
            
            # Track best F1 too
            if val_metrics['f1'] > self.best_f1:
                self.best_f1 = val_metrics['f1']
            
            self.save_checkpoint(epoch, val_iou, is_best)
            
            # Print summary
            epoch_time = time.time() - start_time
            print(f'\nEpoch {epoch}/{num_epochs} Summary:')
            print(f'  Train Loss: {train_loss:.4f} | Train mIoU: {train_iou:.4f}')
            print(f'  Val Loss: {val_loss:.4f} | Val mIoU: {val_iou:.4f}')
            print(f'  Val Precision: {val_metrics["precision"]:.4f} | Val Recall: {val_metrics["recall"]:.4f} | Val F1: {val_metrics["f1"]:.4f}')
            print(f'  Per-Class IoU:')
            for class_name, iou_val in per_class_iou.items():
                if not np.isnan(iou_val):
                    print(f'    {class_name}: {iou_val:.4f}')
            print(f'  Best Val mIoU: {self.best_iou:.4f} | Best F1: {self.best_f1:.4f}')
            print(f'  Time: {epoch_time:.2f}s')
            print('-' * 60)
        
        self.writer.close()


def main():
    """Main training function for segmentation"""
    
    # Configuration
    config = {
        'data_dir': './liu_seg_data',
        'batch_size': 4,
        'num_workers': 4,
        'img_size': 512,
        'num_classes': 2,
        'class_names': ['Background', 'Crack'],  # Add class names
        'num_epochs': 300,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'save_dir': './seg_checkpoints',
        'log_dir': './runs/crack_detection',
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }

    print('Configuration:')
    for key, value in config.items():
        print(f'  {key}: {value}')
    print('-' * 60)

    # Load dataset paths
    import glob
    from sklearn.model_selection import train_test_split
    from pair_check import matched_image_paths as image_paths, matched_mask_paths as mask_paths

    # Safety check
    assert len(image_paths) == len(mask_paths), (
        f"Image-mask count mismatch: {len(image_paths)} images vs {len(mask_paths)} masks"
    )

    print(f"Found {len(image_paths)} total image-mask pairs.")

    # Split dataset (80% train, 20% validation)
    train_image_paths, val_image_paths, train_mask_paths, val_mask_paths = train_test_split(
        image_paths, mask_paths, test_size=0.2, random_state=42
    )

    print(f"Training samples: {len(train_image_paths)}")
    print(f"Validation samples: {len(val_image_paths)}")
    print('-' * 60)

    # Create datasets
    train_dataset = SegmentationDataset(
        train_image_paths, 
        train_mask_paths,
        img_size=config['img_size']
    )

    val_dataset = SegmentationDataset(
        val_image_paths,
        val_mask_paths,
        img_size=config['img_size']
    )

    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=config['num_workers'],
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config['batch_size'],
        shuffle=False,
        num_workers=config['num_workers'],
        pin_memory=True
    )
    
    print(f'Train samples: {len(train_dataset)}')
    print(f'Val samples: {len(val_dataset)}')
    print('-' * 60)
    
    # Create model
    model = MobileViTv3SegSkipConnections(num_classes=config['num_classes'])
    model = model.to(config['device'])
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f'Total parameters: {total_params:,}')
    print('-' * 60)
    
    # Loss & Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['learning_rate'], 
                           weight_decay=config['weight_decay'])
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config['num_epochs'])
    
    # Train
    trainer = SegmentationTrainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=config['device'],
        num_classes=config['num_classes'],
        save_dir=config['save_dir'],
        log_dir=config['log_dir'],
        class_names=config['class_names']
    )
    
    trainer.train(config['num_epochs'])
    
    print(f'\nTraining completed!')
    print(f'Best validation mIoU: {trainer.best_iou:.4f}')
    print(f'Best validation F1: {trainer.best_f1:.4f}')


if __name__ == '__main__':
    main()