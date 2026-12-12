import cv2
import numpy as np
from torchvision import datasets, transforms
from step1_data import EMNIST_CLASSES

# Load raw EMNIST test set (with the orientation fix)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.transpose(1, 2))
])
test_dataset = datasets.EMNIST(root="./data", split="balanced", train=False, download=False, transform=transform)

# Pick 5 random characters from the test set
indices = np.random.choice(len(test_dataset), size=5, replace=False)
tiles = []
true_labels = []

for idx in indices:
    img_tensor, label_idx = test_dataset[idx]
    # Convert from [0,1] white-on-black to [0,255] black-on-white (like paper)
    img = (img_tensor.squeeze().numpy() * 255).astype(np.uint8)
    paper_tile = 255 - img
    # Upscale so it resembles a real scanned image
    paper_tile = cv2.resize(paper_tile, (84, 84), interpolation=cv2.INTER_CUBIC)
    tiles.append(paper_tile)
    true_labels.append(EMNIST_CLASSES[label_idx])

# 1. Save a single character image
single_canvas = np.full((160, 160), 255, dtype=np.uint8)
single_canvas[38:122, 38:122] = tiles[0]
cv2.imwrite("emnist_single.png", single_canvas)

# 2. Save a 5-character horizontal strip
strip = np.full((160, 560), 255, dtype=np.uint8)
for i, tile in enumerate(tiles):
    x = 30 + i * 105
    strip[38:122, x:x + 84] = tile
cv2.imwrite("emnist_strip.png", strip)

print(f"Saved emnist_single.png -> True label: {true_labels[0]}")
print(f"Saved emnist_strip.png  -> True labels: {''.join(true_labels)}")