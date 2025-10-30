import os, glob
# hans_mbv3\liu_seg_data\03-Fusion(50IRT) images

mask_dir = "liu_seg_data/03-Fusion(50IRT) images"
print("Mask dir exists:", os.path.exists(mask_dir))
print("Mask dir content:", len(glob.glob(os.path.join(mask_dir, '*.png'))))
