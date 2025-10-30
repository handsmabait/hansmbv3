from PIL import Image
import numpy as np

# Load one ground truth mask
mask_path = "liu_seg_data/04-Ground truth/LAB00162.jpg"
mask = Image.open(mask_path)

print(f"Mask size: {mask.size}")  # Should match image size
print(f"Mask mode: {mask.mode}")  # Should be 'L' (grayscale) or 'P' (palette)

# Convert to numpy to see pixel values
mask_np = np.array(mask)
print(f"Mask shape: {mask_np.shape}")
print(f"Unique values: {np.unique(mask_np)}")  # Should be [0, 1, 2, 3] for 4 classes
print(f"Value range: {mask_np.min()} to {mask_np.max()}")


import matplotlib.pyplot as plt

# Load image and mask
image_path = "liu_seg_data/03-Fusion(50IRT) images/LAB00162.png"
mask_path = "liu_seg_data/04-Ground truth/LAB00162.jpg"

image = Image.open(image_path)
mask = Image.open(mask_path)
mask_np = np.array(mask)

# Create comprehensive visualization
fig, axes = plt.subplots(2, 3, figsize=(18, 12))

# 1. Original image
axes[0, 0].imshow(image)
axes[0, 0].set_title("Original Image", fontsize=14, fontweight='bold')
axes[0, 0].axis('off')

# 2. Grayscale mask
axes[0, 1].imshow(mask, cmap='gray')
axes[0, 1].set_title("Ground Truth (Grayscale)", fontsize=14, fontweight='bold')
axes[0, 1].axis('off')

# 3. Colorized mask
im = axes[0, 2].imshow(mask_np, cmap='viridis')
axes[0, 2].set_title("Ground Truth (Colored)", fontsize=14, fontweight='bold')
plt.colorbar(im, ax=axes[0, 2])  # ← FIXED: plt.colorbar instead of axes.colorbar
axes[0, 2].axis('off')

# 4. Histogram of mask values
axes[1, 0].hist(mask_np.flatten(), bins=100, color='skyblue', edgecolor='black')
axes[1, 0].set_title("Distribution of Pixel Values", fontsize=14, fontweight='bold')
axes[1, 0].set_xlabel("Pixel Value (0-255)")
axes[1, 0].set_ylabel("Frequency")
axes[1, 0].grid(alpha=0.3)

# 5. Binary threshold visualization
binary_mask = (mask_np > 0).astype(np.uint8) * 255
axes[1, 1].imshow(binary_mask, cmap='gray')
axes[1, 1].set_title("Binary (Any Damage vs Background)", fontsize=14, fontweight='bold')
axes[1, 1].axis('off')
crack_pixels = np.sum(mask_np > 0)
total_pixels = mask_np.size
axes[1, 1].text(0.5, -0.1, f'Damage: {crack_pixels/total_pixels*100:.1f}%', 
                ha='center', transform=axes[1, 1].transAxes)

# 6. Overlay
axes[1, 2].imshow(image)
axes[1, 2].imshow(mask_np, alpha=0.5, cmap='jet')
axes[1, 2].set_title("Overlay (Image + Mask)", fontsize=14, fontweight='bold')
axes[1, 2].axis('off')

plt.tight_layout()
plt.savefig('mask_analysis.png', dpi=150, bbox_inches='tight')
plt.show()

# Print detailed statistics
print("=" * 60)
print("MASK STATISTICS")
print("=" * 60)
print(f"Mask size: {mask_np.shape}")
print(f"Value range: {mask_np.min()} to {mask_np.max()}")
print(f"Number of unique values: {len(np.unique(mask_np))}")
print(f"\nValue distribution:")
print(f"  Pixels = 0 (background): {np.sum(mask_np == 0)} ({np.sum(mask_np == 0)/mask_np.size*100:.1f}%)")
print(f"  Pixels = 255 (max): {np.sum(mask_np == 255)} ({np.sum(mask_np == 255)/mask_np.size*100:.1f}%)")
print(f"  Pixels in between: {np.sum((mask_np > 0) & (mask_np < 255))}")

# Check if values cluster around specific values
unique_vals, counts = np.unique(mask_np, return_counts=True)
# Get top 10 most common values
top_indices = np.argsort(counts)[-10:][::-1]
print(f"\nTop 10 most common pixel values:")
for idx in top_indices:
    val = unique_vals[idx]
    count = counts[idx]
    print(f"  Value {val:3d}: {count:7d} pixels ({count/mask_np.size*100:.2f}%)")
# image = Image.open(image_path)
# mask = Image.open(mask_path)

# # Plot side by side
# fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# axes[0].imshow(image)
# axes[0].set_title("Input Image (RGB-IR Fusion)")
# axes[0].axis('off')

# axes[1].imshow(mask, cmap='tab10')  # Colormap for classes
# axes[1].set_title("Ground Truth Mask")
# axes[1].axis('off')

# # Overlay
# axes[2].imshow(image)
# axes[2].imshow(mask, alpha=0.5, cmap='tab10')  # Semi-transparent overlay
# axes[2].set_title("Overlay")
# axes[2].axis('off')

# plt.tight_layout()
# plt.show()
