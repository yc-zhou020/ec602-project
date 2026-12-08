"""Generate the colored shape images used by the example in ``main.py``."""

import glob
import inspect
import json
import random
import struct
import zlib
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


SHAPES = ("circle", "triangle", "square")
COLORS = {
    "red": (230, 25, 25),
    "orange": (255, 165, 0),
    "yellow": (255, 221, 0),
    "green": (60, 179, 113),
    "teal": (15, 200, 200),
    "blue": (15, 90, 255),
    "purple": (145, 75, 245),
    "pink": (245, 105, 180),
}
IMG_SIZE = 64
N_SAMPLES = 32_000
N_TEST_SAMPLES = 4_000
OUT_DIR = "ColorShapeDataset"


def _dataset_directory(out_dir: str | Path | None, name: str)->Path:
    """Use the direct caller's Python file for the default output location.

    Args:
        out_dir: Explicit output directory, or None to use the caller's directory.
        name: Dataset folder name used when out_dir is None.

    Returns:
        Path to the dataset directory.
    """
    if out_dir is not None:
        return Path(out_dir)
    caller_file = inspect.stack()[2].filename
    caller_dir = Path.cwd() if caller_file.startswith("<") else Path(caller_file).resolve().parent
    return caller_dir / name


def _polygon_mask(vertices: np.ndarray, size: int)->np.ndarray:
    """Mark pixels inside a convex polygon, including its edges.

    Args:
        vertices: Polygon corner coordinates as (x, y) pairs.
        size: Width and height of the square mask.

    Returns:
        Boolean mask with shape (size, size).
    """
    y, x = np.mgrid[:size, :size]
    side = np.stack([
        (vertices[(index + 1) % len(vertices), 0] - vertex[0]) * (y - vertex[1])
        - (vertices[(index + 1) % len(vertices), 1] - vertex[1]) * (x - vertex[0])
        for index, vertex in enumerate(vertices)
    ])
    return np.all(side >= -1e-9, axis=0) | np.all(side <= 1e-9, axis=0)


def _rotate(vertices: np.ndarray, cx: float, cy: float, angle: float)->np.ndarray:
    """Rotate polygon vertices around a center.

    Args:
        vertices: Polygon corner coordinates as (x, y) pairs.
        cx: Horizontal coordinate of the rotation center.
        cy: Vertical coordinate of the rotation center.
        angle: Rotation angle in radians.

    Returns:
        Rotated vertex coordinates with the same shape as vertices.
    """
    relative = vertices - (cx, cy)
    cosine, sine = np.cos(angle), np.sin(angle)
    return relative @ np.array([[cosine, sine], [-sine, cosine]]) + (cx, cy)


def draw_shape(
    shape: str,
    color: tuple[int, int, int],
    *,
    rng: random.Random | None = None,
    size: int = IMG_SIZE,
    )->np.ndarray:
    """Draw one random colored shape on a square RGB image.

    Args:
        shape: Shape name from SHAPES.
        color: RGB color as three integers from 0 to 255.
        rng: Random generator for shape placement and rotation; created if None.
        size: Width and height of the output image in pixels.

    Returns:
        Unsigned 8-bit RGB image with shape (size, size, 3).
    """
    if shape not in SHAPES:
        raise ValueError(f"Unknown shape: {shape}")
    rng = random.Random() if rng is None else rng
    image = np.zeros((size, size, 3), dtype=np.uint8)

    while True:
        shape_size = rng.uniform(0.4, 0.8) * size
        cx = rng.uniform(0.3, 0.7) * size
        cy = rng.uniform(0.3, 0.7) * size

        if shape == "circle":
            y, x = np.mgrid[:size, :size]
            mask = (x - cx) ** 2 + (y - cy) ** 2 <= (shape_size / 2) ** 2
            break

        if shape == "square":
            vertices = np.array([
                [cx - shape_size / 2, cy - shape_size / 2],
                [cx + shape_size / 2, cy - shape_size / 2],
                [cx + shape_size / 2, cy + shape_size / 2],
                [cx - shape_size / 2, cy + shape_size / 2],
            ])
        else:
            top = cy - shape_size / 2 * np.cos(np.pi / 6)
            bottom = top + shape_size * np.sin(np.pi / 3)
            vertices = np.array([
                [cx, top],
                [cx + shape_size / 2, bottom],
                [cx - shape_size / 2, bottom],
            ])
        vertices = _rotate(vertices, cx, cy, rng.random() * 2 * np.pi)
        if np.all((vertices >= 0) & (vertices <= size - 1)):
            mask = _polygon_mask(vertices, size)
            break

    image[mask] = color
    return image


def _png_chunk(kind: bytes, data: bytes)->bytes:
    """Build one PNG chunk.

    Args:
        kind: Four-byte PNG chunk type.
        data: Chunk payload bytes.

    Returns:
        Encoded PNG chunk bytes, including length and checksum.
    """
    body = kind + data
    return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))


def _save_rgb_png(path: Path, image: np.ndarray)->None:
    """Save an 8-bit RGB array as PNG using only the standard library.

    Args:
        path: Destination PNG file.
        image: Image array with shape (height, width, 3).
    """
    height, width, _ = image.shape
    scanlines = b"".join(b"\0" + row.tobytes() for row in image)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + _png_chunk(b"IDAT", zlib.compress(scanlines))
        + _png_chunk(b"IEND", b"")
    )


def _blur(image: np.ndarray, sigma: float)->np.ndarray:
    """Apply a Gaussian blur without an additional image library.

    Args:
        image: RGB image to blur.
        sigma: Gaussian standard deviation in pixels.

    Returns:
        Blurred unsigned 8-bit RGB image.
    """
    radius = round(3 * sigma)
    positions = np.arange(-radius, radius + 1)
    kernel = np.exp(-(positions ** 2) / (2 * sigma ** 2))
    kernel /= kernel.sum()
    result = image.astype(float)
    for axis in (0, 1):
        padding = [(0, 0)] * result.ndim
        padding[axis] = (radius, radius)
        padded = np.pad(result, padding, mode="constant")
        result = sum(
            weight * np.take(padded, range(offset, offset + image.shape[axis]), axis=axis)
            for offset, weight in enumerate(kernel)
        )
    return np.rint(np.clip(result, 0, 255)).astype(np.uint8)


def _translate(image: np.ndarray, dx: int, dy: int)->np.ndarray:
    """Move the shape while filling exposed pixels with black.

    Args:
        image: RGB image to translate.
        dx: Horizontal shift in pixels; positive values move right.
        dy: Vertical shift in pixels; positive values move down.

    Returns:
        Translated image with the same shape as image.
    """
    result = np.zeros_like(image)
    height, width = image.shape[:2]
    x_start, x_end = max(0, -dx), min(width, width - dx)
    y_start, y_end = max(0, -dy), min(height, height - dy)
    result[y_start + dy:y_end + dy, x_start + dx:x_end + dx] = image[
        y_start:y_end, x_start:x_end
    ]
    return result


def _postprocess_test_image(
    image: np.ndarray, rng: random.Random, noise_rng: np.random.Generator,
)->tuple[np.ndarray, str]:
    """Select one of the visual changes shown in the test examples.

    Args:
        image: Clean RGB test image.
        rng: Random generator for method selection and its parameters.
        noise_rng: NumPy generator for image noise.

    Returns:
        Processed image and the name of the applied method.
    """
    method = rng.choice(("sparse_noise", "blur", "light_noise", "strong_noise", "shift"))
    height, width = image.shape[:2]
    if method == "sparse_noise":
        result = image.copy()
        for _ in range(rng.randint(1, 5)):
            x, y = rng.randrange(width), rng.randrange(height)
            result[y, x] = image.reshape(-1, 3).max(axis=0)
        return result, method
    if method == "blur":
        return _blur(image, rng.uniform(2.5, 4.5) * width / IMG_SIZE), method
    if method in ("light_noise", "strong_noise"):
        std = rng.uniform(15, 30) if method == "light_noise" else rng.uniform(55, 85)
        noise = noise_rng.normal(0, std, image.shape)
        result = np.rint(np.clip(image.astype(float) + noise, 0, 255)).astype(np.uint8)
        return result, method
    min_shift = max(1, round(width * 14 / IMG_SIZE))
    max_shift = max(min_shift, round(width * 28 / IMG_SIZE))
    offset = rng.choice((-1, 1)) * rng.randint(min_shift, max_shift)
    if rng.choice((True, False)):
        return _translate(image, offset, 0), method
    return _translate(image, 0, offset), method


def plot_samples_grid(out_dir: str | Path = OUT_DIR)->Path:
    """Save one sample per color and shape from the training images.

    Args:
        out_dir: ColorShapeDataset directory containing the train images.

    Returns:
        Path to the saved samples_q1.png image.
    """
    directory = Path(out_dir)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    color_order = sorted(COLORS)
    fig, axes = plt.subplots(len(color_order), len(SHAPES), figsize=(6.6, 17.6), facecolor="black")
    fig.patch.set_facecolor("black")
    for row, color_name in enumerate(color_order):
        for column, shape in enumerate(SHAPES):
            ax = axes[row, column]
            ax.set_facecolor("black")
            matches = sorted(glob.glob(str(directory / "train" / f"*_{shape}_{color_name}.png")))
            if matches:
                ax.imshow(plt.imread(matches[0]))
            else:
                ax.text(0.5, 0.5, "N/A", color="white", ha="center", va="center")
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("white")
                spine.set_linewidth(1.5)
            if row == 0:
                ax.set_title(shape, fontsize=12)
            if column == 0:
                text_color = tuple(channel / 255 for channel in COLORS[color_name])
                ax.set_ylabel(color_name, rotation=0, labelpad=40, color=text_color, va="center")
    plt.tight_layout(pad=2.0)
    plt.subplots_adjust(left=0.18, top=0.95, wspace=0.08, hspace=0.08)
    output_path = directory / "samples_q1.png"
    fig.savefig(output_path, dpi=150, facecolor="black")
    plt.close(fig)
    return output_path


def ColorShapeDataset(
    out_dir: str | Path | None = None,
    n_samples: int = N_SAMPLES,
    *,
    n_test_samples: int = N_TEST_SAMPLES,
    seed: int | None=50,
    plot_grid: bool = False,
    size: int = IMG_SIZE,
)->Path:
    """Write clean training images and transformed test images in COCO layout.

    ``category_id`` labels the shape. ``color_id`` is an extra color label.
    Bounding boxes and segmentation are empty because they are not annotated.

    Args:
        out_dir: Output dataset directory, or None to create ColorShapeDataset beside the caller.
        n_samples: Number of clean training images to generate.
        n_test_samples: Number of transformed test images to generate.
        seed: Random seed for reproducible images and transformations.
        plot_grid: Whether to save a grid of training examples as samples_q1.png.
        size: Width and height of each square image in pixels.

    Returns:
        Path to the generated ColorShapeDataset directory.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    if n_test_samples < 1:
        raise ValueError("n_test_samples must be positive")
    if type(size) is not int:
        raise TypeError("size must be an integer")
    if size < 2:
        raise ValueError("size must be at least 2")
    directory = _dataset_directory(out_dir, OUT_DIR)
    directory.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    noise_rng = np.random.default_rng(seed)
    categories = [
        {"id": index, "name": shape, "supercategory": "shape"}
        for index, shape in enumerate(SHAPES, start=1)
    ]
    color_categories = [
        {"id": index, "name": name}
        for index, name in enumerate(COLORS, start=1)
    ]
    color_ids = {item["name"]: item["id"] for item in color_categories}
    color_items = list(COLORS.items())
    annotation_dir = directory / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    for split, count in (("train", n_samples), ("test", n_test_samples)):
        image_dir = directory / split
        image_dir.mkdir(parents=True, exist_ok=True)
        images: list[dict[str, object]] = []
        annotations: list[dict[str, object]] = []
        for index in range(count):
            shape = rng.choice(SHAPES)
            color_name, color = rng.choice(color_items)
            image = draw_shape(shape, color, rng=rng, size=size)
            area = int(np.count_nonzero(np.any(image, axis=2)))
            method = None
            if split == "test":
                image, method = _postprocess_test_image(image, rng, noise_rng)
                if method == "shift":
                    area = int(np.count_nonzero(np.any(image, axis=2)))
            file_name = f"{index:05d}_{shape}_{color_name}.png"
            _save_rgb_png(image_dir / file_name, image)
            image_id = index + 1
            images.append({
                "id": image_id, "file_name": file_name,
                "width": size, "height": size,
            })
            annotation: dict[str, object] = {
                "id": image_id,
                "image_id": image_id,
                "category_id": SHAPES.index(shape) + 1,
                "color_id": color_ids[color_name],
                "bbox": [],
                "segmentation": [],
                "area": area,
                "iscrowd": 0,
            }
            if method is not None:
                annotation["postprocessing"] = method
            annotations.append(annotation)
        dataset = {
            "info": {"description": "Synthetic colored shapes", "version": "1.0"},
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": categories,
            "color_categories": color_categories,
        }
        (annotation_dir / f"instances_{split}.json").write_text(
            json.dumps(dataset, indent=2), encoding="utf-8"
        )
    if plot_grid:
        plot_samples_grid(directory)
    return directory


def LineDataset(
    out_dir: str | Path | None = None,
    seed: int = 50,
    *,
    size: int = 64,
    variance: float = 0.01,
    images_per_class: int = 100,
    training_per_class: int = 80,
    min_line_width: int = 2,
    max_line_width: int = 3,
    min_aspect_ratio: int = 7,
)->Path:
    """Generate clean vertical and horizontal line images in COCO layout.

    Each class has training_per_class training images; the remainder are test
    images. Test images use the same drawing process, with no postprocessing.

    Args:
        out_dir: Output dataset directory, or None to create LineDataset beside the caller.
        seed: Random seed for reproducible lines and train/test assignment.
        size: Width and height of each square image in pixels.
        variance: Variance of Gaussian pixel noise added before clipping.
        images_per_class: Total number of images generated for each line direction.
        training_per_class: Number of images per direction assigned to train.
        min_line_width: Minimum line width in pixels.
        max_line_width: Maximum line width in pixels.
        min_aspect_ratio: Minimum line length-to-width ratio, exceeded by each line.

    Returns:
        Path to the generated LineDataset directory.
    """
    if images_per_class < 1:
        raise ValueError("images_per_class must be positive")
    if not 1 <= training_per_class <= images_per_class:
        raise ValueError("training_per_class must be between 1 and images_per_class")
    if min_aspect_ratio < 1:
        raise ValueError("min_aspect_ratio must be positive")

    directory = _dataset_directory(out_dir, "LineDataset")
    rng = np.random.default_rng(seed)
    max_width = min(max_line_width, (size - 1) // min_aspect_ratio)
    if max_width < min_line_width:
        raise ValueError(
            f"size must be at least {min_aspect_ratio * min_line_width + 1} "
            f"to fit a line with aspect ratio > {min_aspect_ratio}"
        )

    categories = [
        {"id": 1, "name": "vertical", "supercategory": "line"},
        {"id": 2, "name": "horizontal", "supercategory": "line"},
    ]
    images: dict[str, list[dict[str, object]]] = {"train": [], "test": []}
    annotations: dict[str, list[dict[str, object]]] = {"train": [], "test": []}
    for split in ("train", "test"):
        (directory / split).mkdir(parents=True, exist_ok=True)

    image_id = 1
    for class_id, class_name in ((1, "vertical"), (2, "horizontal")):
        training_indices = set(rng.permutation(images_per_class)[:training_per_class])
        for index in range(images_per_class):
            pixels = np.zeros((size, size, 3))
            width = int(rng.integers(min_line_width, max_width + 1))
            minimum_length = min_aspect_ratio * width + 1
            length = int(rng.integers(minimum_length, size + 1))
            start = int(rng.integers(0, size - length + 1))
            position = int(rng.integers(0, size - width + 1))
            color = rng.integers(1, 256, size=3) / 255.0
            if class_name == "vertical":
                pixels[start:start + length, position:position + width, :] = color
                x, y, box_width, box_height = position, start, width, length
            else:
                pixels[position:position + width, start:start + length, :] = color
                x, y, box_width, box_height = start, position, length, width
            pixels += rng.normal(0.0, np.sqrt(variance), pixels.shape)
            pixels = np.round(np.clip(pixels, 0.0, 1.0) * 255).astype(np.uint8)

            split = "train" if index in training_indices else "test"
            file_name = f"{class_name}_{index + 1:03d}.png"
            _save_rgb_png(directory / split / file_name, pixels)
            images[split].append({
                "id": image_id, "file_name": file_name, "width": size, "height": size,
            })
            annotations[split].append({
                "id": image_id,
                "image_id": image_id,
                "category_id": class_id,
                "bbox": [],
                "area": box_width * box_height,
                "segmentation": [[
                    x, y, x + box_width, y,
                    x + box_width, y + box_height, x, y + box_height,
                ]],
                "iscrowd": 0,
            })
            image_id += 1

    annotation_dir = directory / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "test"):
        dataset = {
            "info": {"description": "Synthetic vertical and horizontal lines", "version": "1.0"},
            "licenses": [],
            "images": images[split],
            "annotations": annotations[split],
            "categories": categories,
        }
        (annotation_dir / f"instances_{split}.json").write_text(
            json.dumps(dataset, indent=2), encoding="utf-8"
        )
    return directory
