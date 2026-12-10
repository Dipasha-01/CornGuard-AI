from pathlib import Path
import shutil
import hashlib

from sklearn.model_selection import train_test_split


# Project directories
PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "data"
SPLIT_DIR = PROJECT_DIR / "splits"


# Dataset classes
CLASS_NAMES = [
    "Blight",
    "Common_Rust",
    "Gray_Leaf_Spot",
    "Healthy"
]


# Image formats
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
}


print("Project directory:", PROJECT_DIR)
print("Dataset directory:", DATASET_DIR)
print("Split directory:", SPLIT_DIR)
# Collect all images with their class labels
all_images = []

for class_name in CLASS_NAMES:
    class_folder = DATASET_DIR / class_name

    for file_path in class_folder.iterdir():
        if (
            file_path.is_file()
            and file_path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            all_images.append({
                "path": file_path,
                "class": class_name
            })


print("\nTotal images found:", len(all_images))


# Calculate MD5 hash for every image
hash_to_images = {}

for image in all_images:
    with open(image["path"], "rb") as f:
        file_hash = hashlib.md5(f.read()).hexdigest()

    hash_to_images.setdefault(file_hash, []).append(image)


# Find duplicate groups
duplicate_groups = [
    group
    for group in hash_to_images.values()
    if len(group) > 1
]


print("Duplicate groups found:", len(duplicate_groups))

for i, group in enumerate(duplicate_groups, start=1):
    print(f"\nDuplicate group {i}:")
    
    for image in group:
        print(
            f"  {image['class']} -> "
            f"{image['path'].name}"
        )
# Files from conflicting duplicate groups
# These will be excluded from model development.
EXCLUDED_FILES = {
    "Corn_Blight (1104).jpg",
    "Corn_Gray_Spot (564).jpg",
    "Corn_Blight (77).jpg",
    "Corn_Gray_Spot (19).jpg"
}


# Remove conflicting duplicate files from the modeling dataset
usable_images = [
    image
    for image in all_images
    if image["path"].name not in EXCLUDED_FILES
]


print("\nDataset preparation:")
print("Original images :", len(all_images))
print("Excluded images :", len(all_images) - len(usable_images))
print("Usable images   :", len(usable_images))        
# Check class distribution after excluding problematic files

usable_class_counts = {}

for class_name in CLASS_NAMES:
    count = sum(
        1
        for image in usable_images
        if image["class"] == class_name
    )
    
    usable_class_counts[class_name] = count


print("\nUsable images by class:")
for class_name in CLASS_NAMES:
    print(
        f"{class_name:<20}: "
        f"{usable_class_counts[class_name]}"
    )

print(
    "\nTotal usable images:",
    sum(usable_class_counts.values())
)
# Create labels and file paths for splitting
file_paths = [image["path"] for image in usable_images]
labels = [image["class"] for image in usable_images]


# First split: 70% training, 30% temporary
train_paths, temp_paths, train_labels, temp_labels = train_test_split(
    file_paths,
    labels,
    test_size=0.30,
    random_state=42,
    stratify=labels
)


# Second split: 15% validation, 15% test
val_paths, test_paths, val_labels, test_labels = train_test_split(
    temp_paths,
    temp_labels,
    test_size=0.50,
    random_state=42,
    stratify=temp_labels
)


print("\nDataset split:")
print("Training images   :", len(train_paths))
print("Validation images :", len(val_paths))
print("Test images       :", len(test_paths))
print("Total             :", len(train_paths) + len(val_paths) + len(test_paths))

from collections import Counter

print("\nClass distribution:")

print("Train:", Counter(train_labels))
print("Validation:", Counter(val_labels))
print("Test:", Counter(test_labels))
# Create split folders
for split_name, paths, labels in [
    ("train", train_paths, train_labels),
    ("validation", val_paths, val_labels),
    ("test", test_paths, test_labels)
]:
    for path, label in zip(paths, labels):
        destination = SPLIT_DIR / split_name / label
        destination.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination / path.name)

print("\nImages copied successfully.")