import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt
from step1_data import EMNIST_CLASSES
from step2_preprocess import preprocess_image
from step3_segment import segment_characters
from step4_train_cnn import HandwritingCNN

def load_trained_model(model_path="emnist_cnn.pth"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = HandwritingCNN(num_classes=len(EMNIST_CLASSES)).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device, weights_only=True))
    model.eval()
    return model, device

def tiles_to_tensor(tiles, device):
    """Converts a list of 28x28 uint8 tiles into a normalized PyTorch batch tensor."""
    arr = np.array(tiles, dtype=np.float32) / 255.0
    # Apply the exact same normalization used during EMNIST training
    arr = (arr - 0.1307) / 0.3081
    tensor = torch.tensor(arr).unsqueeze(1).to(device)  # Shape: (N, 1, 28, 28)
    return tensor

def reconstruct_text(boxes, predictions):
    """Groups predicted characters into lines and inserts spaces based on box gaps."""
    if not boxes:
        return ""

    avg_width = np.mean([w for (_, _, w, _) in boxes])
    lines = []
    current_line = predictions[0]

    for i in range(1, len(boxes)):
        prev_x, prev_y, prev_w, prev_h = boxes[i - 1]
        curr_x, curr_y, curr_w, curr_h = boxes[i]

        # Detect new line if vertical jump is large
        if curr_y - prev_y > prev_h * 0.8:
            lines.append(current_line)
            current_line = predictions[i]
        else:
            # Insert a space if horizontal gap between boxes is wide
            gap = curr_x - (prev_x + prev_w)
            if gap > avg_width * 0.6:
                current_line += " "
            current_line += predictions[i]

    lines.append(current_line)
    return "\n".join(lines)

def recognize_form(image_path, model_path="emnist_cnn.pth"):
    # 1. Preprocess & Segment
    gray, _, _, cleaned = preprocess_image(image_path)
    boxes, tiles = segment_characters(cleaned)

    if not tiles:
        print("No characters detected in the image.")
        return ""

    # 2. Load Model & Predict
    model, device = load_trained_model(model_path)
    batch = tiles_to_tensor(tiles, device)

    with torch.no_grad():
        logits = model(batch)
        probs = torch.softmax(logits, dim=1)
        confidences, pred_indices = torch.max(probs, dim=1)

    predictions = [EMNIST_CLASSES[idx.item()] for idx in pred_indices]
    conf_scores = [c.item() * 100 for c in confidences]

    # 3. Reconstruct Full Text
    extracted_text = reconstruct_text(boxes, predictions)
    print("\n--- Extracted Form Text ---")
    print(extracted_text)
    print("---------------------------\n")

    # 4. Visualize Annotated Form
    annotated = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    for (x, y, w, h), char, conf in zip(boxes, predictions, conf_scores):
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (0, 180, 0), 2)
        label = f"{char} ({conf:.0f}%)"
        cv2.putText(
            annotated, label, (x, max(15, y - 6)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 0, 0), 1
        )

    plt.figure(figsize=(12, 5))
    plt.imshow(annotated)
    plt.title("Automated Form Recognition Output")
    plt.axis("off")
    plt.tight_layout()
    plt.show()

    return extracted_text

if __name__ == "__main__":
    # Test on the sample form first; replace with your own scanned handwriting image anytime
    recognize_form("emnist_strip.png")
    recognize_form("emnist_digits.png")