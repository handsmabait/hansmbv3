import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import os
from pathlib import Path

# Import your model
from mobilevitv3_seg import mobilevit_v3_seg_unet


class CrackPredictor:
    """
    Predictor for crack segmentation using trained MobileViTv3
    """
    def __init__(self, checkpoint_path, num_classes=2, img_size=512, device=None):
        """
        Initialize predictor
        
        Args:
            checkpoint_path: Path to trained model checkpoint (.pth file)
            num_classes: Number of classes (2 for binary: background + crack)
            img_size: Input image size (should match training)
            device: 'cuda' or 'cpu' (auto-detect if None)
        """
        self.num_classes = num_classes
        self.img_size = img_size
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Loading model on {self.device}...")
        
        # Create model
        self.model = mobilevit_v3_seg_unet(num_classes=num_classes)
        
        # Load checkpoint
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()
        
        print(f"✓ Model loaded successfully!")
        print(f"  Checkpoint epoch: {checkpoint.get('epoch', 'N/A')}")
        print(f"  Validation IoU: {checkpoint.get('val_iou', 'N/A'):.4f}")
    
    def preprocess_image(self, image_path):
        """Load and preprocess image"""
        # Load image
        image = Image.open(image_path).convert('RGB')
        original_size = image.size
        
        # Resize
        image_resized = image.resize((self.img_size, self.img_size))
        
        # To numpy and normalize
        image_np = np.array(image_resized).astype(np.float32) / 255.0
        
        # Transpose to CHW format and add batch dimension
        image_tensor = torch.from_numpy(image_np.transpose(2, 0, 1)).unsqueeze(0)
        
        return image_tensor, image, original_size
    
    def predict(self, image_path, return_probs=False):
        """
        Predict segmentation mask for an image
        
        Args:
            image_path: Path to input image
            return_probs: If True, return probability map instead of class indices
            
        Returns:
            pred_mask: Predicted segmentation mask
            original_image: Original input image
        """
        # Preprocess
        image_tensor, original_image, original_size = self.preprocess_image(image_path)
        image_tensor = image_tensor.to(self.device)
        
        # Predict
        with torch.no_grad():
            output = self.model(image_tensor)  # [1, num_classes, H, W]
            
            if return_probs:
                # Return probability for crack class
                probs = F.softmax(output, dim=1)
                pred_mask = probs[0, 1].cpu().numpy()  # Crack probability
            else:
                # Return class indices
                pred_mask = output.argmax(dim=1)[0].cpu().numpy()  # [H, W]
        
        # Resize back to original size
        pred_mask_resized = self._resize_mask(pred_mask, original_size)
        
        return pred_mask_resized, original_image
    
    def _resize_mask(self, mask, target_size):
        """Resize mask to target size"""
        # Convert to PIL
        if mask.dtype == np.float32:
            # Probability map
            mask_pil = Image.fromarray((mask * 255).astype(np.uint8))
            mask_resized = mask_pil.resize(target_size, Image.BILINEAR)
            return np.array(mask_resized).astype(np.float32) / 255.0
        else:
            # Class indices
            mask_pil = Image.fromarray(mask.astype(np.uint8))
            mask_resized = mask_pil.resize(target_size, Image.NEAREST)
            return np.array(mask_resized)
    
    def visualize(self, image_path, save_path=None, show_confidence=False):
        """
        Visualize prediction results
        
        Args:
            image_path: Path to input image
            save_path: Path to save visualization (if None, just display)
            show_confidence: Show confidence/probability map
        """
        # Predict
        if show_confidence:
            pred_mask, original_image = self.predict(image_path, return_probs=True)
        else:
            pred_mask, original_image = self.predict(image_path, return_probs=False)
        
        # Create visualization
        fig, axes = plt.subplots(1, 3, figsize=(18, 6))
        
        # Original image
        axes[0].imshow(original_image)
        axes[0].set_title("Original Image", fontsize=14, fontweight='bold')
        axes[0].axis('off')
        
        # Prediction
        if show_confidence:
            im = axes[1].imshow(pred_mask, cmap='hot', vmin=0, vmax=1)
            axes[1].set_title("Crack Confidence", fontsize=14, fontweight='bold')
            plt.colorbar(im, ax=axes[1], label='Probability')
        else:
            axes[1].imshow(pred_mask, cmap='gray', vmin=0, vmax=1)
            axes[1].set_title("Predicted Mask", fontsize=14, fontweight='bold')
        axes[1].axis('off')
        
        # Overlay
        axes[2].imshow(original_image)
        if show_confidence:
            # Show crack probability as red overlay
            overlay = np.zeros((*pred_mask.shape, 4))
            overlay[:, :, 0] = 1.0  # Red channel
            overlay[:, :, 3] = pred_mask * 0.6  # Alpha based on confidence
            axes[2].imshow(overlay)
        else:
            # Binary mask overlay
            mask_colored = np.zeros((*pred_mask.shape, 4))
            mask_colored[pred_mask > 0, 0] = 1.0  # Red for cracks
            mask_colored[pred_mask > 0, 3] = 0.6  # Semi-transparent
            axes[2].imshow(mask_colored)
        
        axes[2].set_title("Overlay", fontsize=14, fontweight='bold')
        axes[2].axis('off')
        
        plt.tight_layout()
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Saved visualization to {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def predict_batch(self, image_dir, output_dir, visualize=True):
        """
        Predict on multiple images
        
        Args:
            image_dir: Directory containing input images
            output_dir: Directory to save predictions
            visualize: If True, save visualizations; if False, save masks only
        """
        # Create output directory
        os.makedirs(output_dir, exist_ok=True)
        
        # Get all images
        image_files = [
            f for f in os.listdir(image_dir) 
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
        ]
        
        print(f"Processing {len(image_files)} images...")
        
        for i, img_file in enumerate(image_files):
            print(f"[{i+1}/{len(image_files)}] {img_file}")
            
            img_path = os.path.join(image_dir, img_file)
            
            if visualize:
                # Save visualization
                save_path = os.path.join(
                    output_dir, 
                    f"{Path(img_file).stem}_prediction.png"
                )
                self.visualize(img_path, save_path=save_path)
            else:
                # Save mask only
                pred_mask, _ = self.predict(img_path)
                mask_path = os.path.join(
                    output_dir,
                    f"{Path(img_file).stem}_mask.png"
                )
                # Save as binary image (0=black, 255=white)
                mask_img = Image.fromarray((pred_mask * 255).astype(np.uint8))
                mask_img.save(mask_path)
        
        print(f"\n✓ Processing complete! Results saved to {output_dir}")
    
    def calculate_crack_percentage(self, image_path):
        """Calculate percentage of image covered by cracks"""
        pred_mask, _ = self.predict(image_path)
        
        total_pixels = pred_mask.size
        crack_pixels = np.sum(pred_mask > 0)
        crack_percentage = (crack_pixels / total_pixels) * 100
        
        return crack_percentage


# ==================== Usage Examples ====================

def predict_single_image():
    """Example: Predict on a single image"""
    
    # Initialize predictor
    predictor = CrackPredictor(
        checkpoint_path='best_model.pth',  # Your trained model
        num_classes=2,
        img_size=512,
        device='cuda'  # or 'cpu'
    )
    
    
    # Predict and visualize
    image_path = "03-Fusion(50IRT) images/test_image.jpg"
    predictor.visualize(image_path, save_path='prediction_result.png')
    
    # Get crack percentage
    crack_pct = predictor.calculate_crack_percentage(image_path)
    print(f"Crack coverage: {crack_pct:.2f}%")


def predict_multiple_images():
    """Example: Predict on multiple images"""
    
    # Initialize predictor
    predictor = CrackPredictor(
        checkpoint_path='best_model.pth',
        num_classes=2,
        img_size=512
    )
    
    # Process entire directory
    predictor.predict_batch(
        image_dir="03-Fusion(50IRT) images",
        output_dir="predictions",
        visualize=True
    )


def predict_with_confidence():
    """Example: Show confidence/probability map"""
    
    predictor = CrackPredictor(
        checkpoint_path='best_model.pth',
        num_classes=2,
        img_size=512
    )
    
    # Visualize with confidence
    predictor.visualize(
        "03-Fusion(50IRT) images/test_image.jpg",
        save_path='confidence_map.png',
        show_confidence=True
    )


def batch_analysis():
    """Example: Analyze multiple images and save statistics"""
    
    predictor = CrackPredictor(
        checkpoint_path='best_model.pth',
        num_classes=2,
        img_size=512
    )
    
    image_dir = "03-Fusion(50IRT) images"
    image_files = [f for f in os.listdir(image_dir) if f.endswith('.jpg')]
    
    results = []
    
    print("Analyzing images...")
    for img_file in image_files:
        img_path = os.path.join(image_dir, img_file)
        crack_pct = predictor.calculate_crack_percentage(img_path)
        results.append({
            'filename': img_file,
            'crack_percentage': crack_pct
        })
        print(f"{img_file}: {crack_pct:.2f}%")
    
    # Save to CSV
    import csv
    with open('crack_analysis.csv', 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['filename', 'crack_percentage'])
        writer.writeheader()
        writer.writerows(results)
    
    print("\n✓ Analysis saved to crack_analysis.csv")


# ==================== Main ====================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Crack Segmentation Predictor')
    parser.add_argument('--checkpoint', type=str, default='best_model.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--image', type=str, help='Single image to predict')
    parser.add_argument('--image_dir', type=str, help='Directory of images to predict')
    parser.add_argument('--output_dir', type=str, default='predictions',
                        help='Output directory for predictions')
    parser.add_argument('--img_size', type=int, default=512,
                        help='Input image size')
    parser.add_argument('--confidence', action='store_true',
                        help='Show confidence map instead of binary mask')
    parser.add_argument('--analyze', action='store_true',
                        help='Perform crack coverage analysis')
    
    args = parser.parse_args()
    
    # Initialize predictor
    predictor = CrackPredictor(
        checkpoint_path=args.checkpoint,
        num_classes=2,
        img_size=args.img_size
    )
    
    if args.image:
        # Single image prediction
        print(f"Predicting on: {args.image}")
        predictor.visualize(
            args.image,
            save_path=f"{args.output_dir}/prediction.png",
            show_confidence=args.confidence
        )
        
        if args.analyze:
            crack_pct = predictor.calculate_crack_percentage(args.image)
            print(f"Crack coverage: {crack_pct:.2f}%")
    
    elif args.image_dir:
        # Batch prediction
        print(f"Processing directory: {args.image_dir}")
        predictor.predict_batch(
            image_dir=args.image_dir,
            output_dir=args.output_dir,
            visualize=True
        )
        
        if args.analyze:
            batch_analysis()
    
    else:
        print("Please provide --image or --image_dir")
        print("\nExamples:")
        print("  python predictor.py --image test.jpg")
        print("  python predictor.py --image_dir ./test_images --output_dir ./results")
        print("  python predictor.py --image test.jpg --confidence --analyze")


##python predict.py --checkpoint .\seg_checkpoints\best_checkpoint.pth --image .\pca_test.png  --confidence