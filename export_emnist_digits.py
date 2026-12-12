import cv2
import numpy as np
from torchvision import datasets, transforms

# Load raw EMNIST test set (with orientation fix)
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Lambda(lambda x: x.transpose(1, 2))
])
test_dataset = datasets.EMNIST(root="./data", split="balanced", train=False, download=False, transform=transform)

# Grab one sample for each digit 0 through 9
digit_tiles = {}
for img_tensor, label_idx in test_dataset:
    if 0 <= label_idx <= 9 and label_idx not in digit_tiles:
        img = (img_tensor.squeeze().numpy() * 255).astype(np.uint8)
        paper_tile = 255 - img
        paper_tile = cv2.resize(paper_tile, (84, 84), interpolation=cv2.INTER_CUBIC)
        digit_tiles[label_idx] = paper_tile
    if len(digit_tiles) == 10:
        break

# Arrange digits 0-9 in two rows of 5 (like a form)
canvas = np.full((300, 560), 255, dtype=np.uint8)
for digit in range(10):
    row = digit // 5
    col = digit % 5
    y = 35 + row * 135
    x = 30 + col * 105
    canvas[y:y + 84, x:x + 84] = digit_tiles[digit]

cv2.imwrite("emnist_digits.png", canvas)
print("Saved emnist_digits.png -> True labels:\n01234\n56789")