import cv2
import numpy as np
import matplotlib.pyplot as plt
from step2_preprocess import preprocess_image

def sort_contours_reading_order(boxes, line_threshold=25):
    """
    Sorts bounding boxes (x, y, w, h) into reading order:
    top-to-bottom by line, then left-to-right within each line.
    """
    if not boxes:
        return []

    # First sort roughly by top Y coordinate
    boxes = sorted(boxes, key=lambda b: b[1])
    lines = []
    current_line = [boxes[0]]

    for box in boxes[1:]:
        # If the vertical distance from the current line is small, keep on same line
        if abs(box[1] - current_line[0][1]) <= line_threshold:
            current_line.append(box)
        else:
            lines.append(sorted(current_line, key=lambda b: b[0]))
            current_line = [box]

    lines.append(sorted(current_line, key=lambda b: b[0]))

    # Flatten lines back into a single ordered list
    return [box for line in lines for box in line]

def format_to_emnist_tile(char_crop, target_size=28, padding=4):
    """
    Centers a cropped character inside a 28x28 black square while
    preserving its aspect ratio (matching EMNIST formatting).
    """
    h, w = char_crop.shape
    inner_size = target_size - (2 * padding)

    # Scale while preserving aspect ratio
    scale = inner_size / max(h, w)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    resized = cv2.resize(char_crop, (new_w, new_h), interpolation=cv2.INTER_AREA)

    # Paste centered onto a 28x28 black canvas
    canvas = np.zeros((target_size, target_size), dtype=np.uint8)
    x_offset = (target_size - new_w) // 2
    y_offset = (target_size - new_h) // 2
    canvas[y_offset:y_offset + new_h, x_offset:x_offset + new_w] = resized

    return canvas

def segment_characters(cleaned_binary, min_w=5, min_h=12):
    """
    Finds character contours, filters out leftover noise, sorts them,
    and returns bounding boxes plus 28x28 character tiles.
    """
    contours, _ = cv2.findContours(
        cleaned_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        # Filter out tiny remaining speckles
        if w >= min_w and h >= min_h:
            boxes.append((x, y, w, h))

    sorted_boxes = sort_contours_reading_order(boxes)

    tiles = []
    for (x, y, w, h) in sorted_boxes:
        crop = cleaned_binary[y:y + h, x:x + w]
        tile = format_to_emnist_tile(crop)
        tiles.append(tile)

    return sorted_boxes, tiles

def visualize_segmentation(original_gray, boxes, tiles):
    # Draw green bounding boxes and index numbers on the form
    boxed_img = cv2.cvtColor(original_gray, cv2.COLOR_GRAY2RGB)
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(boxed_img, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(
            boxed_img, str(i + 1), (x, max(15, y - 5)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1
        )

    # Plot 1: Detected bounding boxes
    plt.figure(figsize=(10, 4))
    plt.imshow(boxed_img)
    plt.title(f"Detected & Ordered Characters ({len(boxes)} found)")
    plt.axis("off")
    plt.show()

    # Plot 2: Extracted 28x28 EMNIST-ready tiles
    cols = min(8, len(tiles))
    rows = (len(tiles) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 1.5, rows * 1.5))
    axes = np.array(axes).reshape(-1)

    for i, ax in enumerate(axes):
        if i < len(tiles):
            ax.imshow(tiles[i], cmap="gray")
            ax.set_title(f"#{i + 1}")
        ax.axis("off")

    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    # Uses the sample_form.png created in Step 2
    gray, _, _, cleaned = preprocess_image("sample_form.png")
    boxes, tiles = segment_characters(cleaned)
    print(f"Segmented {len(tiles)} characters into 28x28 tiles.")
    visualize_segmentation(gray, boxes, tiles)