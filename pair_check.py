import os
import glob

# === Paths ===
img_dir = r'D:\testViT\hans_mbv3\liu_seg_data\03-Fusion(50IRT) images'
mask_dir = r'D:\testViT\hans_mbv3\liu_seg_data\04-Ground truth'

# === Collect all image and mask files ===
img_files = sorted(glob.glob(os.path.join(img_dir, '*.*')))
mask_files = sorted(glob.glob(os.path.join(mask_dir, '*.*')))

# === Extract base filenames (without extensions) ===
img_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in img_files}
mask_dict = {os.path.splitext(os.path.basename(p))[0]: p for p in mask_files}

# === Find intersection (files that exist in both) ===
common_names = sorted(list(set(img_dict.keys()) & set(mask_dict.keys())))

print(f"Total images found: {len(img_files)}")
print(f"Total masks found: {len(mask_files)}")
print(f"Matched pairs: {len(common_names)}")

# === Build final matched path lists ===
matched_image_paths = [img_dict[name] for name in common_names]
matched_mask_paths = [mask_dict[name] for name in common_names]

# === Optional: Print a few examples ===
print("\nSample pairs:")
for i in range(min(5, len(common_names))):
    print(f"{os.path.basename(matched_image_paths[i])}  <->  {os.path.basename(matched_mask_paths[i])}")

# === Use these lists in your main training script ===
print("\n✅ Use `matched_image_paths` and `matched_mask_paths` in place of `image_paths` and `mask_paths`.")
