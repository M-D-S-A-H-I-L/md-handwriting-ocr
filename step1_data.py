import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

# 47 classes in EMNIST 'balanced' split
EMNIST_CLASSES = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabdefghnqrt"

def get_dataloaders(batch_size=64, data_dir="./data"):
    # Fix EMNIST transpose quirk so images are upright like scanned documents
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Lambda(lambda x: x.transpose(1, 2)),  # Fix orientation
        transforms.Normalize((0.1307,), (0.3081,))
    ])

    train_dataset = datasets.EMNIST(
        root=data_dir,
        split="balanced",
        train=True,
        download=True,
        transform=transform
    )

    test_dataset = datasets.EMNIST(
        root=data_dir,
        split="balanced",
        train=False,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader

def visualize_samples(loader, num_samples=12):
    images, labels = next(iter(loader))
    fig, axes = plt.subplots(2, 6, figsize=(12, 4))
    
    for i, ax in enumerate(axes.flat):
        if i >= num_samples:
            break
        img = images[i].squeeze().numpy()
        label_char = EMNIST_CLASSES[labels[i].item()]
        ax.imshow(img, cmap="gray")
        ax.set_title(f"Label: {label_char}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    train_loader, test_loader = get_dataloaders()
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Test samples:     {len(test_loader.dataset)}")
    visualize_samples(train_loader)