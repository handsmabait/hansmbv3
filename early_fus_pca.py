import cv2
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from tqdm import tqdm

class RGBIRFusion:
    def __init__(self, output_size=(512, 512)):
        """
        RGB-IR Registration and PCA Fusion Pipeline
        
        Args:
            output_size: Target size for output images (height, width)
        """
        self.output_size = output_size
        
    def register_images(self, rgb_img, ir_img, method='ecc'):
        """
        Register IR image to RGB image using intensity-based alignment
        
        Args:
            rgb_img: RGB image (H, W, 3)
            ir_img: IR image (H, W) grayscale
            method: 'ecc' or 'orb' registration method
            
        Returns:
            Aligned IR image same size as RGB
        """
        # Convert RGB to grayscale for registration
        rgb_gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
        
        # Resize IR to match RGB dimensions initially for registration
        ir_resized = cv2.resize(ir_img, (rgb_img.shape[1], rgb_img.shape[0]), 
                                interpolation=cv2.INTER_CUBIC)
        
        if method == 'ecc':
            # Enhanced Correlation Coefficient (ECC) alignment
            # Define motion model (affine allows rotation, scale, translation)
            warp_mode = cv2.MOTION_AFFINE
            warp_matrix = np.eye(2, 3, dtype=np.float32)
            
            # Define termination criteria
            criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 
                       5000, 1e-6)
            
            try:
                # Run ECC algorithm
                (cc, warp_matrix) = cv2.findTransformECC(
                    rgb_gray, ir_resized, warp_matrix, warp_mode, criteria,
                    inputMask=None, gaussFiltSize=5
                )
                
                # Warp IR image to align with RGB
                ir_aligned = cv2.warpAffine(
                    ir_resized, warp_matrix, 
                    (rgb_img.shape[1], rgb_img.shape[0]),
                    flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP
                )
                
                print(f"  ECC correlation: {cc:.4f}")
                
            except cv2.error as e:
                print(f"  ECC failed, using resized IR: {e}")
                ir_aligned = ir_resized
                
        elif method == 'orb':
            # Feature-based registration with ORB
            ir_aligned = self._feature_based_registration(rgb_gray, ir_resized)
        else:
            ir_aligned = ir_resized
            
        return ir_aligned
    
    def _feature_based_registration(self, rgb_gray, ir_img):
        """Feature-based registration using ORB features"""
        # Detect ORB features
        orb = cv2.ORB_create(nfeatures=5000)
        
        kp1, des1 = orb.detectAndCompute(rgb_gray, None)
        kp2, des2 = orb.detectAndCompute(ir_img, None)
        
        if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
            print("  Not enough features, skipping ORB registration")
            return ir_img
        
        # Match features
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(des1, des2, k=2)
        
        # Apply ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.75 * n.distance:
                    good_matches.append(m)
        
        if len(good_matches) < 4:
            print(f"  Only {len(good_matches)} matches, skipping homography")
            return ir_img
        
        # Extract matched keypoints
        src_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # Find homography
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        
        if M is None:
            print("  Homography failed")
            return ir_img
        
        # Warp IR image
        h, w = rgb_gray.shape
        ir_aligned = cv2.warpPerspective(ir_img, M, (w, h))
        
        print(f"  ORB: {len(good_matches)} matches, {mask.sum()} inliers")
        
        return ir_aligned
    
    def pca_fusion(self, rgb_img, ir_img):
        """
        Fuse RGB (3 channels) + IR (1 channel) into 3 channels using PCA
        
        Args:
            rgb_img: RGB image (H, W, 3), values 0-255
            ir_img: IR image (H, W), values 0-255
            
        Returns:
            Fused 3-channel image (H, W, 3)
        """
        h, w = rgb_img.shape[:2]
        
        # Stack into 4-channel representation
        # Shape: (H, W, 4) where channels are [R, G, B, IR]
        ir_3d = ir_img.reshape(h, w, 1)
        four_channel = np.concatenate([rgb_img, ir_3d], axis=2)
        
        # Reshape to (num_pixels, 4) for PCA
        pixels = four_channel.reshape(-1, 4).astype(np.float32)
        
        # Normalize to 0-1 range for PCA
        pixels = pixels / 255.0
        
        # Apply PCA to reduce from 4 channels to 3
        pca = PCA(n_components=3)
        fused_pixels = pca.fit_transform(pixels)
        
        # Get explained variance ratio
        explained_var = pca.explained_variance_ratio_
        print(f"  PCA variance: {explained_var[0]:.3f}, {explained_var[1]:.3f}, {explained_var[2]:.3f} (total: {explained_var.sum():.3f})")
        
        # Normalize fused output to 0-255 range
        # Use percentile-based normalization for robustness
        for i in range(3):
            channel = fused_pixels[:, i]
            p_low, p_high = np.percentile(channel, [2, 98])
            channel = np.clip((channel - p_low) / (p_high - p_low), 0, 1)
            fused_pixels[:, i] = channel
        
        # Reshape back to image and convert to uint8
        fused_img = (fused_pixels * 255).astype(np.uint8).reshape(h, w, 3)
        
        return fused_img
    
    def process_pair(self, rgb_path, ir_path, method='ecc', visualize=False):
        """
        Process a single RGB-IR pair: register, resize, and fuse
        
        Args:
            rgb_path: Path to RGB image
            ir_path: Path to IR image
            method: Registration method ('ecc' or 'orb')
            visualize: Whether to show visualization
            
        Returns:
            Fused 3-channel image (512, 512, 3)
        """
        # Load images
        rgb_img = cv2.imread(str(rgb_path))
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
        
        ir_img = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
        
        print(f"Processing: {Path(rgb_path).name}")
        print(f"  RGB shape: {rgb_img.shape}, IR shape: {ir_img.shape}")
        
        # Step 1: Register IR to RGB
        ir_aligned = self.register_images(rgb_img, ir_img, method=method)
        
        # Step 2: Resize both to target size
        rgb_resized = cv2.resize(rgb_img, self.output_size, 
                                 interpolation=cv2.INTER_AREA)
        ir_resized = cv2.resize(ir_aligned, self.output_size, 
                                interpolation=cv2.INTER_AREA)
        
        # Step 3: PCA Fusion
        fused_img = self.pca_fusion(rgb_resized, ir_resized)
        
        if visualize:
            self.visualize_results(rgb_resized, ir_resized, fused_img)
        
        return fused_img
    
    def visualize_results(self, rgb, ir, fused):
        """Visualize the fusion results"""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        axes[0].imshow(rgb)
        axes[0].set_title('RGB (Resized)')
        axes[0].axis('off')
        
        axes[1].imshow(ir, cmap='gray')
        axes[1].set_title('IR (Registered & Resized)')
        axes[1].axis('off')
        
        axes[2].imshow(fused)
        axes[2].set_title('PCA Fused (3-channel)')
        axes[2].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def process_batch(self, rgb_dir, ir_dir, output_dir, method='ecc', 
                     rgb_pattern='*.jpg', ir_pattern='*.jpg'):
        """
        Process entire dataset in batch
        
        Args:
            rgb_dir: Directory containing RGB images
            ir_dir: Directory containing IR images
            output_dir: Directory to save fused images
            method: Registration method
            rgb_pattern: Glob pattern for RGB files
            ir_pattern: Glob pattern for IR files
        """
        rgb_dir = Path(rgb_dir)
        ir_dir = Path(ir_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Get image pairs (assuming same filenames)
        rgb_files = sorted(rgb_dir.glob(rgb_pattern))
        
        print(f"Found {len(rgb_files)} RGB images")
        print(f"Output directory: {output_dir}")
        
        for rgb_path in tqdm(rgb_files, desc="Processing pairs"):
            # Find corresponding IR image
            ir_path = ir_dir / rgb_path.name
            
            if not ir_path.exists():
                # Try different extension
                ir_path = ir_dir / (rgb_path.stem + '.png')
            
            if not ir_path.exists():
                print(f"Warning: No IR pair found for {rgb_path.name}, skipping")
                continue
            
            try:
                # Process the pair
                fused_img = self.process_pair(rgb_path, ir_path, method=method)
                
                # Save result
                output_path = output_dir / rgb_path.name
                fused_bgr = cv2.cvtColor(fused_img, cv2.COLOR_RGB2BGR)
                cv2.imwrite(str(output_path), fused_bgr)
                
            except Exception as e:
                print(f"Error processing {rgb_path.name}: {e}")
                continue


# Example usage
if __name__ == "__main__":
    # Initialize fusion pipeline
    fusion = RGBIRFusion(output_size=(512, 512))
    
    # Example 1: Process single pair with visualization
    print("=" * 60)
    print("Example 1: Single pair processing")
    print("=" * 60)
    
    fused = fusion.process_pair(
        rgb_path='owndata_rgb.jpg',
        ir_path='owndata_1.jpg',
        method='ecc',
        visualize=True
    )
    
    # Example 2: Batch process entire dataset
    print("\n" + "=" * 60)
    print("Example 2: Batch processing")
    print("=" * 60)
    
    # fusion.process_batch(
    #     rgb_dir='path/to/rgb_folder',
    #     ir_dir='path/to/ir_folder',
    #     output_dir='path/to/output_folder',
    #     method='ecc',  # or 'orb'
    #     rgb_pattern='*.jpg',
    #     ir_pattern='*.jpg'
    # )
    
    print("\n" + "=" * 60)
    print("Setup complete! Uncomment the examples above to use.")
    print("=" * 60)