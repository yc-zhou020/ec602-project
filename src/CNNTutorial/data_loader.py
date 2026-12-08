"""Batch loader for COCO-style image classification datasets."""

import json
from collections.abc import Iterator
from pathlib import Path

from matplotlib.image import imread
import numpy as np

from .error_message_template import format_type_error, format_value_error


class COCODataLoader:

    def __init__(
        self,
        dataset_dir: str | Path,
        split: str = "train",
        *,
        validation_fraction: float = 0.2,
        batch_size: int = 32,
        shuffle: bool = True,
        seed: int | None = None,
        label_field: str = "category_id",
        encode_labels: bool = True)->None:
        """Select records for the requested split and prepare batch iteration.

        Args:
            dataset_dir: Path to the COCO format dataset.
            split: Dataset portion to load: "train", "validation", or "test".
            validation_fraction: Fraction of train images assigned to validation; between 0 and 1.
            batch_size: Maximum number of images loaded per batch.
            shuffle: Whether to randomize the order in which images are loaded.
            seed: Random seed for reproducible splitting and loading order.
            label_field: Annotation field used as each image's target.
            encode_labels: Whether to map target values to zero-based class indices.
        """

        if not isinstance(split, str):
            raise TypeError(format_type_error("split", split, "a string"))
        if split not in ("train", "validation", "test"):
            raise ValueError(format_value_error(
                "split", split, "'train', 'validation', or 'test'"
            ))
        if isinstance(validation_fraction, bool) or not isinstance(validation_fraction, float):
            raise TypeError(format_type_error(
                "validation_fraction", validation_fraction, "a float"
            ))
        if not 0 < validation_fraction < 1:
            raise ValueError(format_value_error(
                "validation_fraction", validation_fraction, "a float between 0 and 1"
            ))
        if type(batch_size) is not int:
            raise TypeError(format_type_error("batch_size", batch_size, "an integer"))
        if batch_size < 1:
            raise ValueError(format_value_error("batch_size", batch_size, "a positive integer"))
        if not isinstance(label_field, str):
            raise TypeError(format_type_error("label_field", label_field, "a string"))
        if not label_field:
            raise ValueError(format_value_error("label_field", label_field, "a non-empty field name"))

        root = Path(dataset_dir)
        source_split = "test" if split == "test" else "train"
        annotation_path = root / "annotations" / f"instances_{source_split}.json"
        data = json.loads(annotation_path.read_text(encoding="utf-8"))
        self.encode_labels = encode_labels
        class_indices: dict[object, int] = {}
        self.class_names: list[str] = []
        if encode_labels:
            category_key = (
                "categories" if label_field == "category_id"
                else f"{label_field.removesuffix('_id')}_categories"
            )
            categories = data.get(category_key)
            if categories is None:
                # Include every split so the same value has the same index in train and test.
                values = {
                    annotation[label_field]
                    for path in annotation_path.parent.glob("instances_*.json")
                    for annotation in json.loads(path.read_text(encoding="utf-8"))["annotations"]
                }
                categories = [{"id": value, "name": str(value)} for value in values]
            categories = sorted(categories, key=lambda item: item["id"])
            self.class_names = [item["name"] for item in categories]
            class_indices = {item["id"]: index for index, item in enumerate(categories)}

        annotations_by_image: dict[int, list[dict[str, object]]] = {}
        for annotation in data["annotations"]:
            annotations_by_image.setdefault(annotation["image_id"], []).append(annotation)

        self.records: list[tuple[Path, object]] = []
        for image in data["images"]:
            image_id = image["id"]
            label_value = annotations_by_image[image_id][0][label_field]
            target = class_indices[label_value] if encode_labels else label_value
            self.records.append((root / source_split / image["file_name"], target))

        if source_split == "train":
            count = len(self.records)
            split_seed = 50 if seed is None else seed
            permutation = np.random.default_rng(split_seed).permutation(count)
            validation_count = round(count * validation_fraction)
            validation_indices = set(int(index) for index in permutation[:validation_count])
            self.records = [
                record for index, record in enumerate(self.records)
                if (index in validation_indices) == (split == "validation")
            ]

        self.batch_size = batch_size
        self.shuffle = shuffle
        self.rng = np.random.default_rng(seed)

    def __len__(self)->int:
        """Return the number of batches, including a final partial batch.

        Returns:
            Number of batches in this split.
        """
        return (len(self.records) + self.batch_size - 1) // self.batch_size

    def __iter__(self)->Iterator[tuple[np.ndarray, np.ndarray]]:
        """Load one epoch of image and label batches on demand.

        Returns:
            Iterator of (images, targets) batches; images have shape (B, C, H, W).
        """
        indices = np.arange(len(self.records))
        if self.shuffle:
            indices = self.rng.permutation(indices)
        for start in range(0, len(indices), self.batch_size):
            images: list[np.ndarray] = []
            labels: list[object] = []
            for index in indices[start:start + self.batch_size]:
                image_path, label = self.records[int(index)]
                image = np.asarray(imread(image_path))
                if image.ndim == 2:
                    image = np.repeat(image[:, :, None], 3, axis=2)
                elif image.ndim == 3 and image.shape[2] == 4:
                    image = image[:, :, :3]
                pixels = image.astype(np.float32)
                if np.issubdtype(image.dtype, np.integer):
                    pixels /= 255.0
                images.append(pixels.transpose(2, 0, 1))
                labels.append(label)
            batch = np.stack(images)
            label_array = np.asarray(labels, dtype=np.int64 if self.encode_labels else np.float32)
            if not self.encode_labels and label_array.ndim == 1:
                label_array = label_array[:, None]
            yield batch, label_array


