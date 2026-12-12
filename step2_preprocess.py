import cv2
import numpy as np
import matplotlib.pyplot as plt

def preprocess_image(image_path):
    """
    Loads a scanned image, removes noise, and returns a clean
    inverted binary image (white text on black background).
    """
    # 1. Load image in grayscale
    gray = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Could not load image at: {image_path}")

    # 2. Noise removal (Gaussian Blur smooths paper texture and speckles)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    # 3. Binarization (Adaptive Thresholding handles uneven scanner lighting)
    # THRESH_BINARY_INV makes ink white (255) and background black (0) to match EMNIST
    binary = cv2.adaptiveThreshold(
        blurred,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=15,
        C=8
    )

    # 4. Morphological Opening (erodes small noise dots, then dilates strokes back)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    return gray, blurred, binary, cleaned

def create_sample_noisy_form(filename="sample_form.png"):
    """Generates a synthetic noisy scanned form for immediate testing."""
    # Off-white paper background with uneven lighting gradient
    img = np.full((200, 600), 235, dtype=np.uint8)
    gradient = np.linspace(-25, 25, 600).astype(np.int16)
    img = np.clip(img.astype(np.int16) + gradient, 0, 255).astype(np.uint8)

    # Draw simulated handwritten text
    cv2.putText(img, "ID: 4829", (40, 85), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 2.0, (30,), 4, cv2.LINE_AA)
    cv2.putText(img, "CODE A7B", (40, 165), cv2.FONT_HERSHEY_SCRIPT_COMPLEX, 2.0, (30,), 4, cv2.LINE_AA)

    # Add random scanner noise (salt & pepper)
    noise = np.random.normal(0, 15, img.shape)
    noisy_img = np.clip(img + noise, 0, 255).astype(np.uint8)

    cv2.imwrite(filename, noisy_img)
    return filename

def visualize_pipeline(gray, blurred, binary, cleaned):
    stages = [
        ("1. Original Grayscale", gray),
        ("2. Gaussian Blurred", blurred),
        ("3. Adaptive Binarized", binary),
        ("4. Morphologically Cleaned", cleaned),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6))
    for ax, (title, img) in zip(axes.flat, stages):
        ax.imshow(img, cmap="gray")
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Creates a sample noisy image automatically (replace with your own image path anytime)
    test_image = create_sample_noisy_form("sample_form.png")
    gray, blurred, binary, cleaned = preprocess_image(test_image)
    visualize_pipeline(gray, blurred, binary, cleaned)