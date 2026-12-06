import os
import shutil
import imagehash
from PIL import Image
from sklearn.model_selection import train_test_split

RAW_ROOT = "raw_kaggle_data"
OUTPUT_DIR = "dataset"
TRAIN_DIR = os.path.join(OUTPUT_DIR, "train")
VAL_DIR = os.path.join(OUTPUT_DIR, "val")

# 1. Standardize messy Kaggle folder names to match your clean architecture
CLASS_MAPPING = {
    "vitamin a": "Vitamin_A",
    "vitamin_a": "Vitamin_A",
    "vitamina": "Vitamin_A",
    "vitamin b": "Vitamin_B12",
    "vitamin b12": "Vitamin_B12",
    "vitamin_b12": "Vitamin_B12",
    "vitamin c": "Vitamin_C",
    "vitamin_c": "Vitamin_C",
    "vitamin d": "Vitamin_D",
    "vitamin_d": "Vitamin_D",
    "healthy": "Healthy",
    "normal": "Healthy"
}

def collect_images_by_class(root_dir):
    class_files = {}
    for root, _, files in os.walk(root_dir):
        folder_name = os.path.basename(root).strip().lower()
        # Map known folder names or clean spaces to underscores
        target_class = CLASS_MAPPING.get(folder_name, os.path.basename(root).replace(" ", "_"))
        
        imgs = [
            os.path.join(root, f) for f in files
            if f.lower().endswith(('.png', '.jpg', '.jpeg', '.webp'))
        ]
        if imgs:
            class_files.setdefault(target_class, []).extend(imgs)
    return class_files

# 2. Prevent Data Leakage: Remove exact & near-duplicates globally across all folders
def deduplicate_images(class_files, threshold=5):
    seen_hashes = []
    cleaned_files = {}
    removed_count = 0

    for cls, paths in class_files.items():
        cleaned_files[cls] = []
        for path in paths:
            try:
                with Image.open(path) as img:
                    img_hash = imagehash.phash(img.convert("RGB"))
                
                # Check against all previously seen images (prevents cross-folder leakage)
                if any(img_hash - h <= threshold for h in seen_hashes):
                    removed_count += 1
                    continue
                
                seen_hashes.append(img_hash)
                cleaned_files[cls].append(path)
            except Exception as e:
                print(f"Skipping corrupted file {path}: {e}")

    print(f"[Leakage Prevention] Removed {removed_count} duplicate/augmented images.")
    return cleaned_files

# 3. Execute 80/20 Stratified Split
raw_classes = collect_images_by_class(RAW_ROOT)
clean_classes = deduplicate_images(raw_classes)

for cls, paths in clean_classes.items():
    if len(paths) < 5:
        print(f"Skipping folder '{cls}' (too few images: {len(paths)})")
        continue

    os.makedirs(os.path.join(TRAIN_DIR, cls), exist_ok=True)
    os.makedirs(os.path.join(VAL_DIR, cls), exist_ok=True)

    train_paths, val_paths = train_test_split(paths, test_size=0.20, random_state=42)

    for idx, src in enumerate(train_paths):
        ext = os.path.splitext(src)[1]
        shutil.copy(src, os.path.join(TRAIN_DIR, cls, f"{cls}_train_{idx:04d}{ext}"))

    for idx, src in enumerate(val_paths):
        ext = os.path.splitext(src)[1]
        shutil.copy(src, os.path.join(VAL_DIR, cls, f"{cls}_val_{idx:04d}{ext}"))

    print(f"Class '{cls}': {len(train_paths)} train | {len(val_paths)} val")

print("\nDone! Your dataset/ folder is ready.")
