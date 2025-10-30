import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
from tqdm import tqdm

class RGBIRFusion:
    def __init__(self, output_size=(512, 512), fusion_alpha=0.5, ir_is_colored=True):
        """
        RGB-IR Registration and Luminance-Based Fusion Pipeline
        Based on FLIR Patent US8565547 - Infrared Resolution Enhancement with Fusion
        
        Args:
            output_size: Target size for output images (height, width)
            fusion_alpha: Weight for fusion (0-1). Default 0.5 = 50/50 blend
            ir_is_colored: True if IR images are pseudo-colored (thermal colormap),
                          False if IR images are grayscale
        """
        self.output_size = output_size
        self.fusion_alpha = fusion_alpha
        self.ir_is_colored = ir_is_colored
        
    def register_images(self, rgb_img, ir_img, method='edge_ecc', fast_mode=True):
        """
        Register IR image to RGB image with robust alignment
        
        Args:
            rgb_img: RGB image (H, W, 3)
            ir_img: IR image (H, W) grayscale
            method: 'edge_ecc' (recommended), 'ecc_robust', 'ecc_simple', or 'orb'
            fast_mode: Downsample for faster registration (recommended)
            
        Returns:
            Aligned IR image same size as RGB, success flag
        """
        # Convert RGB to grayscale for registration
        rgb_gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
        
        # Convert IR to grayscale for registration (if it's colored)
        if len(ir_img.shape) == 3:
            ir_gray_for_reg = cv2.cvtColor(ir_img, cv2.COLOR_RGB2GRAY)
        else:
            ir_gray_for_reg = ir_img
        
        # Resize IR to match RGB dimensions for registration
        if len(ir_img.shape) == 3:
            # Colored IR - resize with color channels
            ir_resized = cv2.resize(ir_img, (rgb_img.shape[1], rgb_img.shape[0]), 
                                    interpolation=cv2.INTER_CUBIC)
            ir_gray_resized = cv2.resize(ir_gray_for_reg, (rgb_img.shape[1], rgb_img.shape[0]), 
                                        interpolation=cv2.INTER_CUBIC)
        else:
            # Grayscale IR
            ir_resized = cv2.resize(ir_img, (rgb_img.shape[1], rgb_img.shape[0]), 
                                    interpolation=cv2.INTER_CUBIC)
            ir_gray_resized = ir_resized
        
        # SPEED UP: Downsample for registration (2-4x faster, minimal accuracy loss)
        if fast_mode:
            max_dim = 800
            h, w = rgb_gray.shape
            if max(h, w) > max_dim:
                scale = max_dim / max(h, w)
                new_w, new_h = int(w * scale), int(h * scale)
                rgb_gray_small = cv2.resize(rgb_gray, (new_w, new_h))
                ir_gray_small = cv2.resize(ir_gray_resized, (new_w, new_h))
                print(f"  ⚡ Fast mode: downsampled to {new_w}x{new_h} for registration")
            else:
                rgb_gray_small = rgb_gray
                ir_gray_small = ir_gray_resized
                scale = 1.0
        else:
            rgb_gray_small = rgb_gray
            ir_gray_small = ir_gray_resized
            scale = 1.0
        
        if method == 'edge_ecc':
            warp_matrix, success = self._edge_based_ecc_registration(rgb_gray_small, ir_gray_small)
            if success and warp_matrix is not None:
                # Scale warp matrix back to original size if we downsampled
                if scale != 1.0:
                    warp_matrix[:, 2] /= scale  # Scale translation components
                # Apply to full-resolution IR (colored or grayscale)
                ir_aligned = cv2.warpAffine(ir_resized, warp_matrix,
                                           (rgb_img.shape[1], rgb_img.shape[0]),
                                           flags=cv2.INTER_LINEAR)
                return ir_aligned, True
            else:
                return ir_resized, False
        elif method == 'ecc_robust':
            return self._ecc_registration_robust(rgb_gray_small, ir_gray_small, ir_resized)
        elif method == 'ecc_simple':
            return self._ecc_registration_simple(rgb_gray_small, ir_gray_small, ir_resized)
        elif method == 'orb':
            return self._feature_based_registration(rgb_gray_small, ir_gray_small, ir_resized)
        else:
            return ir_resized, False
    
    def _edge_based_ecc_registration(self, rgb_gray, ir_img):
        """
        Edge-based ECC registration - works better for cracks!
        Registers based on edge structures (cracks) rather than texture
        
        Returns:
            warp_matrix, success_flag
        """
        print("  🔍 EDGE-BASED registration (matching crack structures)...")
        
        # Step 1: Enhance contrast
        rgb_enhanced = cv2.equalizeHist(rgb_gray)
        ir_enhanced = cv2.equalizeHist(ir_img)
        
        # Step 2: Extract edges (cracks appear as edges in both modalities)
        rgb_edges = cv2.Canny(rgb_enhanced, 50, 150)
        ir_edges = cv2.Canny(ir_enhanced, 50, 150)
        
        # Dilate edges slightly to make them more robust
        kernel = np.ones((3, 3), np.uint8)
        rgb_edges = cv2.dilate(rgb_edges, kernel, iterations=1)
        ir_edges = cv2.dilate(ir_edges, kernel, iterations=1)
        
        # Step 3: Register based on edge maps
        motion_models = [
            (cv2.MOTION_EUCLIDEAN, "Euclidean"),
            (cv2.MOTION_AFFINE, "Affine"),
        ]
        
        best_matrix = None
        best_cc = -1
        
        for motion_type, motion_name in motion_models:
            try:
                warp_matrix = np.eye(2, 3, dtype=np.float32)
                # Reduced iterations for speed
                criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 
                           5000, 1e-5)
                
                print(f"    Trying {motion_name}...", end=' ')
                
                (cc, warp_matrix) = cv2.findTransformECC(
                    rgb_edges.astype(np.float32), 
                    ir_edges.astype(np.float32), 
                    warp_matrix, motion_type, criteria,
                    inputMask=None, gaussFiltSize=5
                )
                
                print(f"CC = {cc:.4f}")
                
                if cc > best_cc:
                    best_cc = cc
                    best_matrix = warp_matrix.copy()
                    
                if cc > 0.6:
                    break
                    
            except cv2.error:
                print("failed")
                continue
        
        # Step 4: Check if edge registration worked
        if best_matrix is not None and best_cc > 0.2:
            print(f" EDGE registration: CC = {best_cc:.4f}")
            return best_matrix, True
        else:
            print(f"  ⚠️  Edge registration weak (CC={best_cc:.4f}), trying intensity...")
            # Fallback to intensity-based
            return self._fallback_intensity_registration(rgb_gray, ir_img)
    
    def _fallback_intensity_registration(self, rgb_gray, ir_img):
        """Quick intensity-based fallback"""
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 3000, 1e-5)
        
        # Enhance for better matching
        rgb_norm = cv2.normalize(rgb_gray, None, 0, 255, cv2.NORM_MINMAX)
        ir_norm = cv2.normalize(ir_img, None, 0, 255, cv2.NORM_MINMAX)
        rgb_blur = cv2.GaussianBlur(rgb_norm, (5, 5), 0)
        ir_blur = cv2.GaussianBlur(ir_norm, (5, 5), 0)
        
        try:
            (cc, warp_matrix) = cv2.findTransformECC(
                rgb_blur, ir_blur, warp_matrix, cv2.MOTION_EUCLIDEAN, criteria
            )
            print(f"   Intensity fallback: CC = {cc:.4f}")
            return warp_matrix, (cc > 0.3)
        except cv2.error:
            print(f"   All registration methods failed")
            return None, False
    
    def _ecc_registration_robust(self, rgb_gray, ir_gray, ir_full_res):
        """
        Robust ECC registration trying multiple motion models
        ir_full_res is the full resolution IR (colored or grayscale) to warp
        """
        # Normalize images for better correlation
        rgb_norm = cv2.normalize(rgb_gray, None, 0, 255, cv2.NORM_MINMAX)
        ir_norm = cv2.normalize(ir_gray, None, 0, 255, cv2.NORM_MINMAX)
        
        # Apply Gaussian blur to reduce noise
        rgb_blur = cv2.GaussianBlur(rgb_norm, (5, 5), 0)
        ir_blur = cv2.GaussianBlur(ir_norm, (5, 5), 0)
        
        # Try different motion models in order of complexity
        motion_models = [
            (cv2.MOTION_EUCLIDEAN, "Euclidean (rotation + translation)"),
            (cv2.MOTION_AFFINE, "Affine (rotation + scale + translation)"),
            (cv2.MOTION_TRANSLATION, "Translation only")
        ]
        
        best_result = None
        best_cc = -1
        
        for motion_type, motion_name in motion_models:
            try:
                # Initialize warp matrix
                if motion_type == cv2.MOTION_HOMOGRAPHY:
                    warp_matrix = np.eye(3, 3, dtype=np.float32)
                else:
                    warp_matrix = np.eye(2, 3, dtype=np.float32)
                
                # Termination criteria
                criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 
                           10000, 1e-6)
                
                # Run ECC
                (cc, warp_matrix) = cv2.findTransformECC(
                    rgb_blur, ir_blur, warp_matrix, motion_type, criteria,
                    inputMask=None, gaussFiltSize=5
                )
                
                # Warp IR image (use full resolution colored/grayscale IR)
                if motion_type == cv2.MOTION_HOMOGRAPHY:
                    ir_aligned = cv2.warpPerspective(
                        ir_full_res, warp_matrix,
                        (rgb_gray.shape[1], rgb_gray.shape[0]),
                        flags=cv2.INTER_LINEAR
                    )
                else:
                    ir_aligned = cv2.warpAffine(
                        ir_full_res, warp_matrix,
                        (rgb_gray.shape[1], rgb_gray.shape[0]),
                        flags=cv2.INTER_LINEAR
                    )
                
                print(f"  ✓ {motion_name}: CC = {cc:.4f}")
                
                # Keep best result
                if cc > best_cc:
                    best_cc = cc
                    best_result = ir_aligned
                    
                # If we got good alignment, stop trying
                if cc > 0.7:
                    break
                    
            except cv2.error as e:
                print(f"  ✗ {motion_name} failed: {str(e)[:50]}")
                continue
        
        if best_result is not None and best_cc > 0.3:
            print(f"  → Using best result: CC = {best_cc:.4f}")
            return best_result, True
        else:
            print(f"  → Registration failed, using unaligned IR")
            return ir_full_res, False
    
    def _ecc_registration_simple(self, rgb_gray, ir_gray, ir_full_res):
        """Simple ECC with affine transform"""
        warp_matrix = np.eye(2, 3, dtype=np.float32)
        criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 5000, 1e-6)
        
        try:
            (cc, warp_matrix) = cv2.findTransformECC(
                rgb_gray, ir_gray, warp_matrix, cv2.MOTION_AFFINE, criteria
            )
            
            ir_aligned = cv2.warpAffine(
                ir_full_res, warp_matrix,
                (rgb_gray.shape[1], rgb_gray.shape[0]),
                flags=cv2.INTER_LINEAR
            )
            
            print(f"  ECC CC: {cc:.4f}")
            return ir_aligned, (cc > 0.3)
            
        except cv2.error as e:
            print(f"  ECC failed: {e}")
            return ir_full_res, False
    
    def _feature_based_registration(self, rgb_gray, ir_gray, ir_full_res):
        """Feature-based registration using ORB"""
        # Create ORB detector with more features
        orb = cv2.ORB_create(nfeatures=10000, scaleFactor=1.2, nlevels=8)
        
        # Enhance images for better feature detection
        rgb_enhanced = cv2.equalizeHist(rgb_gray)
        ir_enhanced = cv2.equalizeHist(ir_gray)
        
        # Detect features
        kp1, des1 = orb.detectAndCompute(rgb_enhanced, None)
        kp2, des2 = orb.detectAndCompute(ir_enhanced, None)
        
        if des1 is None or des2 is None or len(des1) < 10 or len(des2) < 10:
            print(f"  Not enough features (RGB: {len(des1) if des1 is not None else 0}, IR: {len(des2) if des2 is not None else 0})")
            return ir_full_res, False
        
        # Match features with BFMatcher
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
        matches = bf.knnMatch(des1, des2, k=2)
        
        # Apply Lowe's ratio test
        good_matches = []
        for match_pair in matches:
            if len(match_pair) == 2:
                m, n = match_pair
                if m.distance < 0.7 * n.distance:
                    good_matches.append(m)
        
        print(f"  ORB matches: {len(good_matches)}")
        
        if len(good_matches) < 10:
            print(f"  Not enough good matches")
            return ir_full_res, False
        
        # Extract matched points
        src_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # Try affine transform first (more stable than homography)
        if len(good_matches) >= 3:
            M = cv2.estimateAffinePartial2D(src_pts, dst_pts, method=cv2.RANSAC, 
                                            ransacReprojThreshold=5.0)[0]
            if M is not None:
                h, w = rgb_gray.shape
                ir_aligned = cv2.warpAffine(ir_full_res, M, (w, h))
                print(f"  ✓ Affine transform successful")
                return ir_aligned, True
        
        # Fallback to homography
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        
        if M is None:
            print(f"  Homography failed")
            return ir_full_res, False
        
        inliers = mask.sum()
        print(f"  ✓ Homography: {inliers}/{len(good_matches)} inliers")
        
        h, w = rgb_gray.shape
        ir_aligned = cv2.warpPerspective(ir_full_res, M, (w, h))
        
        return ir_aligned, (inliers > 10)
    
    def simple_5050_fusion(self, rgb_img, ir_img):
        """
        Simple 50/50 weighted fusion - works with both grayscale and colored IR
        Replicates Canva overlay method: keeps RGB colors + IR information
        
        Formula: Fused = 0.5 × RGB + 0.5 × IR
        
        Args:
            rgb_img: RGB image (H, W, 3), values 0-255
            ir_img: IR image - can be (H, W) grayscale OR (H, W, 3) colored
            
        Returns:
            Fused 3-channel RGB image
        """
        print(f"   50/50 fusion (0.5 RGB + 0.5 IR)...")
        
        # Handle both grayscale and colored IR
        if len(ir_img.shape) == 2:
            # Grayscale IR - replicate to 3 channels
            ir_3channel = np.stack([ir_img, ir_img, ir_img], axis=-1)
            print(f"    IR type: Grayscale → replicated to RGB")
        else:
            # Already 3-channel colored IR - use directly
            ir_3channel = ir_img
            print(f"    IR type: Colored (pseudo-color thermal)")
        
        # Simple 50/50 blend
        fused = 0.5 * rgb_img.astype(np.float32) + 0.5 * ir_3channel.astype(np.float32)
        
        # Clip and convert back to uint8
        fused = np.clip(fused, 0, 255).astype(np.uint8)
        
        print(f"   Fusion complete - 50% visible + 50% infrared")
        
        return fused
    
    def process_pair(self, rgb_path, ir_path, method='edge_ecc', visualize=False):
        """
        Process a single RGB-IR pair: register, resize, and fuse
        
        Args:
            rgb_path: Path to RGB image
            ir_path: Path to IR image
            method: Registration method ('edge_ecc' [RECOMMENDED], 'ecc_robust', 'orb')
            visualize: Whether to show visualization
            
        Returns:
            Fused 3-channel image, registration success flag
        """
        # Load images
        rgb_img = cv2.imread(str(rgb_path))
        rgb_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2RGB)
        
        # Load IR - check if colored or grayscale based on initialization
        if self.ir_is_colored:
            ir_img = cv2.imread(str(ir_path), cv2.IMREAD_COLOR)
            ir_img = cv2.cvtColor(ir_img, cv2.COLOR_BGR2RGB)
        else:
            ir_img = cv2.imread(str(ir_path), cv2.IMREAD_GRAYSCALE)
        
        print(f"\nProcessing: {Path(rgb_path).name}")
        print(f"  RGB shape: {rgb_img.shape}, IR shape: {ir_img.shape}")
        
        # Debug: Check image properties
        print(f"  RGB range: {rgb_img.min()}-{rgb_img.max()}, dtype: {rgb_img.dtype}")
        print(f"  IR range: {ir_img.min()}-{ir_img.max()}, dtype: {ir_img.dtype}")
        
        # Step 1: Register IR to RGB
        ir_aligned, success = self.register_images(rgb_img, ir_img, method=method)
        
        # Step 2: Resize both to target size
        rgb_resized = cv2.resize(rgb_img, self.output_size, 
                                 interpolation=cv2.INTER_AREA)
        ir_resized = cv2.resize(ir_aligned, self.output_size, 
                                interpolation=cv2.INTER_AREA)
        
        # Step 3: Simple 50/50 Fusion
        fused_img = self.simple_5050_fusion(rgb_resized, ir_resized)
        
        if visualize:
            self.visualize_results(rgb_resized, ir_resized, fused_img, success)
        
        return fused_img, success
    
    def visualize_results(self, rgb, ir, fused, registration_success):
        """Visualize the fusion results"""
        fig, axes = plt.subplots(2, 2, figsize=(12, 12))
        
        # RGB
        axes[0, 0].imshow(rgb)
        axes[0, 0].set_title('RGB (Resized)', fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')
        
        # IR
        if len(ir.shape) == 2:
            axes[0, 1].imshow(ir, cmap='gray')
        else:
            axes[0, 1].imshow(ir)
        status = "✓ Aligned" if registration_success else "✗ Not Aligned"
        axes[0, 1].set_title(f'IR (Registered & Resized)\n{status}', 
                             fontsize=14, fontweight='bold')
        axes[0, 1].axis('off')
        
        # Fused
        axes[1, 0].imshow(fused)
        axes[1, 0].set_title(f'50/50 Fusion (0.5 RGB + 0.5 IR)', 
                             fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')
        
        # Difference (to check alignment)
        if len(ir.shape) == 2:
            rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            diff = cv2.absdiff(rgb_gray, ir)
        else:
            # Colored IR - use grayscale version for difference
            rgb_gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            ir_gray = cv2.cvtColor(ir, cv2.COLOR_RGB2GRAY)
            diff = cv2.absdiff(rgb_gray, ir_gray)
        axes[1, 1].imshow(diff, cmap='hot')
        axes[1, 1].set_title('Absolute Difference\n(Lower = Better Alignment)', 
                             fontsize=14, fontweight='bold')
        axes[1, 1].axis('off')
        
        plt.tight_layout()
        plt.show()
    
    def process_batch(self, rgb_dir, ir_dir, output_dir, method='edge_ecc',
                     rgb_pattern='*.jpg', ir_pattern='*.jpg', 
                     save_failed=True):
        """
        Process entire dataset in batch
        
        Args:
            rgb_dir: Directory containing RGB images
            ir_dir: Directory containing IR images
            output_dir: Directory to save fused images
            method: Registration method
            rgb_pattern: Glob pattern for RGB files
            ir_pattern: Glob pattern for IR files
            save_failed: Save images even if registration failed
        """
        rgb_dir = Path(rgb_dir)
        ir_dir = Path(ir_dir)
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create subdirectory for failed registrations
        if save_failed:
            failed_dir = output_dir / 'failed_registration'
            failed_dir.mkdir(exist_ok=True)
        
        # Get image pairs
        rgb_files = sorted(rgb_dir.glob(rgb_pattern))
        
        print(f"\n{'='*60}")
        print(f"Found {len(rgb_files)} RGB images")
        print(f"Output directory: {output_dir}")
        print(f"Registration method: {method}")
        print(f"Method: 50/50 Fusion (0.5 visible + 0.5 infrared)")
        print(f"{'='*60}\n")
        
        stats = {'success': 0, 'failed': 0, 'missing': 0, 'error': 0}
        
        for rgb_path in tqdm(rgb_files, desc="Processing pairs"):
            # Find corresponding IR image
            ir_path = ir_dir / rgb_path.name
            
            if not ir_path.exists():
                # Try different extensions
                for ext in ['.png', '.PNG', '.JPG', '.jpeg', '.JPEG']:
                    ir_path = ir_dir / (rgb_path.stem + ext)
                    if ir_path.exists():
                        break
            
            if not ir_path.exists():
                print(f"⚠ No IR pair found for {rgb_path.name}")
                stats['missing'] += 1
                continue
            
            try:
                # Process the pair
                fused_img, success = self.process_pair(rgb_path, ir_path, 
                                                       method=method)
                
                # Save result
                if success or save_failed:
                    save_dir = output_dir if success else failed_dir
                    output_path = save_dir / rgb_path.name
                    fused_bgr = cv2.cvtColor(fused_img, cv2.COLOR_RGB2BGR)
                    cv2.imwrite(str(output_path), fused_bgr)
                    
                    if success:
                        stats['success'] += 1
                    else:
                        stats['failed'] += 1
                
            except Exception as e:
                print(f" Error processing {rgb_path.name}: {e}")
                stats['error'] += 1
                continue
        
        # Print summary
        print(f"\n{'='*60}")
        print("PROCESSING SUMMARY")
        print(f"{'='*60}")
        print(f"Successful registrations: {stats['success']}")
        print(f"Failed registrations:     {stats['failed']}")
        print(f" Missing IR pairs:         {stats['missing']}")
        print(f" Errors:                   {stats['error']}")
        print(f"{'='*60}\n")


# Example usage
if __name__ == "__main__":
    # Initialize fusion pipeline
    # Set ir_is_colored=True if your IR images are pseudo-colored (thermal colormap)
    # Set ir_is_colored=False if your IR images are grayscale
    fusion = RGBIRFusion(
        output_size=(512, 512),
        fusion_alpha=0.5,
        ir_is_colored=True  # <-- CHANGE THIS based on your IR images!
    )
    
    print("=" * 60)
    print("RGB-IR 50/50 Fusion Pipeline")
    print("=" * 60)
    print("This pipeline performs:")
    print("  1. EDGE-BASED registration (handles rotation)")
    print("  2. Simple 50/50 weighted fusion")
    print("  3. Formula: 0.5 × RGB + 0.5 × IR")
    print("  4. Works with grayscale OR colored IR images")
    print("=" * 60)
    
    # Example 1: Process single pair with visualization
    fused, success = fusion.process_pair(
        rgb_path='owndata_rgb.jpg',
        ir_path='owndata_1.jpg',
        method='edge_ecc',
        visualize=True
    )
    # Example 2: Batch process all 200+ pairs
    # fusion.process_batch(
    #     rgb_dir='path/to/rgb_folder',
    #     ir_dir='path/to/ir_folder',
    #     output_dir='path/to/fused_output',
    #     method='edge_ecc',
    #     save_failed=True
    # )
    
    # Example 3: Adjust opacity if needed
    # fusion.fusion_alpha = 0.4  # Try 0.3, 0.4, 0.5, 0.6, 0.7
    # Then run process_batch again
    
    print("\n🚀 Ready! Uncomment examples above to start.")
    print("💡 Set ir_is_colored=True for thermal colormap IR images")
    print("💡 Set ir_is_colored=False for grayscale IR images")