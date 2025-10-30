import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import time
from tqdm import tqdm
import os

# Import your MobileViT model (assuming it's in mobilevit_v3.py)
from mobilevitv3 import mobilevit_v3_small, mobilevit_v3_base


class Trainer:
    """Training class for MobileViT v3"""
    
    def __init__(self, model, train_loader, val_loader, criterion, optimizer, 
                 scheduler, device, save_dir='checkpoints'):
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = save_dir
        
        # Create checkpoint directory
        os.makedirs(save_dir, exist_ok=True)
        
        # Track best accuracy
        self.best_acc = 0.0
    
    def train_one_epoch(self, epoch):
        """Train for one epoch"""
        self.model.train()  # Set model to training mode
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        # Progress bar
        pbar = tqdm(self.train_loader, desc=f'Epoch {epoch} [Train]')
        
        for batch_idx, (images, targets) in enumerate(pbar):
            # Move data to device (GPU/CPU)
            images = images.to(self.device)
            targets = targets.to(self.device)
            
            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, targets)
            
            # Backward pass
            self.optimizer.zero_grad()  # Clear gradients
            loss.backward()             # Compute gradients
            self.optimizer.step()       # Update weights
            
            # Statistics
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += targets.size(0)
            correct += predicted.eq(targets).sum().item()
            
            # Update progress bar
            accuracy = 100. * correct / total
            pbar.set_postfix({
                'loss': f'{running_loss/(batch_idx+1):.3f}',
                'acc': f'{accuracy:.2f}%'
            })
        
        epoch_loss = running_loss / len(self.train_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def validate(self, epoch):
        """Validate the model"""
        self.model.eval()  # Set model to evaluation mode
        
        running_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.val_loader, desc=f'Epoch {epoch} [Val]')
        
        with torch.no_grad():  # Disable gradient computation
            for batch_idx, (images, targets) in enumerate(pbar):
                images = images.to(self.device)
                targets = targets.to(self.device)
                
                # Forward pass only
                outputs = self.model(images)
                loss = self.criterion(outputs, targets)
                
                # Statistics
                running_loss += loss.item()
                _, predicted = outputs.max(1)
                total += targets.size(0)
                correct += predicted.eq(targets).sum().item()
                
                # Update progress bar
                accuracy = 100. * correct / total
                pbar.set_postfix({
                    'loss': f'{running_loss/(batch_idx+1):.3f}',
                    'acc': f'{accuracy:.2f}%'
                })
        
        epoch_loss = running_loss / len(self.val_loader)
        epoch_acc = 100. * correct / total
        
        return epoch_loss, epoch_acc
    
    def save_checkpoint(self, epoch, val_acc, is_best=False):
        """Save model checkpoint"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'val_acc': val_acc,
            'best_acc': self.best_acc
        }
        
        # Save last checkpoint
        path = os.path.join(self.save_dir, 'last_checkpoint.pth')
        torch.save(checkpoint, path)
        print(f'Saved checkpoint to {path}')
        
        # Save best checkpoint
        if is_best:
            path = os.path.join(self.save_dir, 'best_checkpoint.pth')
            torch.save(checkpoint, path)
            print(f'✓ New best model saved! Accuracy: {val_acc:.2f}%')
    
    def train(self, num_epochs):
        """Full training loop"""
        print(f'Starting training for {num_epochs} epochs...')
        print(f'Device: {self.device}')
        print(f'Train batches: {len(self.train_loader)}')
        print(f'Val batches: {len(self.val_loader)}')
        print('-' * 60)
        
        for epoch in range(1, num_epochs + 1):
            start_time = time.time()
            
            # Train
            train_loss, train_acc = self.train_one_epoch(epoch)
            
            # Validate
            val_loss, val_acc = self.validate(epoch)
            
            # Update learning rate
            if self.scheduler:
                self.scheduler.step()
            
            # Save checkpoint
            is_best = val_acc > self.best_acc
            if is_best:
                self.best_acc = val_acc
            
            self.save_checkpoint(epoch, val_acc, is_best)
            
            # Print epoch summary
            epoch_time = time.time() - start_time
            print(f'\nEpoch {epoch}/{num_epochs} Summary:')
            print(f'  Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%')
            print(f'  Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%')
            print(f'  Best Val Acc: {self.best_acc:.2f}%')
            print(f'  Time: {epoch_time:.2f}s')
            print('-' * 60)


def get_data_loaders(data_dir, batch_size=32, num_workers=4, img_size=224):
    """
    Create training and validation data loaders
    
    Args:
        data_dir: Path to dataset (expects ImageFolder structure)
        batch_size: Batch size for training
        num_workers: Number of worker processes for data loading
        img_size: Input image size
    """
    
    # Data augmentation for training
    train_transform = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.08, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Simple transforms for validation
    val_transform = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),  # 256 for 224
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    # Load datasets
    train_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'train'),
        transform=train_transform
    )
    
    val_dataset = datasets.ImageFolder(
        root=os.path.join(data_dir, 'val'),
        transform=val_transform
    )
    
    # Create data loaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True  # Faster data transfer to GPU
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )
    
    return train_loader, val_loader, len(train_dataset.classes)


def main():
    """Main training function"""
    
    # ==================== Configuration ====================
    config = {
        # Data
        'data_dir': '../data',  # Change this to your dataset path
        'batch_size': 64,
        'num_workers': 4,
        'img_size': 224,
        
        # Model
        'model_size': 'small',  # 'small', 'base', or 'large'
        'num_classes': 1000,    # Will be auto-detected from dataset
        
        # Training
        'num_epochs': 100,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'momentum': 0.9,
        
        # Learning rate schedule
        'use_scheduler': True,
        'scheduler_type': 'cosine',  # 'cosine' or 'step'
        'step_size': 30,
        'gamma': 0.1,
        
        # Checkpointing
        'save_dir': './checkpoints',
        
        # Device
        'device': 'cuda' if torch.cuda.is_available() else 'cpu'
    }
    
    print('Configuration:')
    for key, value in config.items():
        print(f'  {key}: {value}')
    print('-' * 60)
    
    # ==================== Data Loaders ====================
    print('Loading datasets...')
    train_loader, val_loader, num_classes = get_data_loaders(
        config['data_dir'],
        config['batch_size'],
        config['num_workers'],
        config['img_size']
    )
    config['num_classes'] = num_classes
    print(f'Number of classes: {num_classes}')
    print(f'Train samples: {len(train_loader.dataset)}')
    print(f'Val samples: {len(val_loader.dataset)}')
    print('-' * 60)
    
    # ==================== Model ====================
    print('Creating model...')
    if config['model_size'] == 'small':
        model = mobilevit_v3_small(num_classes=config['num_classes'])
    elif config['model_size'] == 'base':
        model = mobilevit_v3_base(num_classes=config['num_classes'])
    else:
        raise ValueError(f"Unknown model size: {config['model_size']}")
    
    model = model.to(config['device'])
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'Total parameters: {total_params:,}')
    print(f'Trainable parameters: {trainable_params:,}')
    print('-' * 60)
    
    # ==================== Loss & Optimizer ====================
    criterion = nn.CrossEntropyLoss()
    
    optimizer = optim.SGD(
        model.parameters(),
        lr=config['learning_rate'],
        momentum=config['momentum'],
        weight_decay=config['weight_decay']
    )
    
    # Learning rate scheduler
    scheduler = None
    if config['use_scheduler']:
        if config['scheduler_type'] == 'cosine':
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, 
                T_max=config['num_epochs']
            )
        elif config['scheduler_type'] == 'step':
            scheduler = optim.lr_scheduler.StepLR(
                optimizer, 
                step_size=config['step_size'],
                gamma=config['gamma']
            )
    
    # ==================== Training ====================
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=config['device'],
        save_dir=config['save_dir']
    )
    
    trainer.train(config['num_epochs'])
    
    print('\nTraining completed!')
    print(f'Best validation accuracy: {trainer.best_acc:.2f}%')


# ==================== For Quick Testing ====================
def quick_test():
    """Quick test with dummy data (no dataset required)"""
    print('Running quick test with dummy data...')
    
    # Create dummy data
    num_samples = 100
    num_classes = 10
    batch_size = 16
    img_size = 224
    
    # Random images and labels
    train_data = torch.randn(num_samples, 3, img_size, img_size)
    train_labels = torch.randint(0, num_classes, (num_samples,))
    
    val_data = torch.randn(num_samples, 3, img_size, img_size)
    val_labels = torch.randint(0, num_classes, (num_samples,))
    
    # Create datasets
    train_dataset = torch.utils.data.TensorDataset(train_data, train_labels)
    val_dataset = torch.utils.data.TensorDataset(val_data, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # Create model
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model = mobilevit_v3_small(num_classes=num_classes).to(device)
    
    # Setup training
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=5)
    
    # Train
    trainer = Trainer(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        save_dir='./test_checkpoints'
    )
    
    trainer.train(num_epochs=5)
    print('Quick test completed!')


if __name__ == '__main__':
    # For quick testing without a real dataset
    # quick_test()
    
    # For actual training with your dataset
    main()