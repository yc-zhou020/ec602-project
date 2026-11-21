"""Feature-map visualization for CNN networks."""

from pathlib import Path

import numpy as np

from .error_message_template import format_type_error, format_value_error


class ShowFeatureMap:
    """Visualize selected output channels at a specified network layer.

    Each feature map is one sample's two-dimensional channel response.

    Args:
        model: network containing a layers sequence
        images: grayscale image (H, W), single image (C_in, H, W),
            image batch (B, C_in, H, W), or a list of (C_in, H, W) arrays.
            A three-dimensional input always denotes one multichannel image.
        layer_index: required target index in model.layers; nested networks
            count as single layers and their complete output is visualized
        c_out_indices: non-empty iterable of output channel indices, each in
            [0, C_out); None selects all channels. Supplied order is preserved.
        image_indices: non-negative original image indices used only as labels,
            one per supplied image; defaults to 0 through B-1. Select samples
            by slicing images before calling, not by setting image_indices.
        plot_name: optional name used in plot titles; None omits the name
        show: whether to call plt.show(), True by default
        path: optional image file path for the combined figure

    Returns:
        ShowFeatureMap storing selected channels as feature_maps with shape
        (B, len(c_out_indices), H, W), plus their original c_out_indices and
        image_indices. Each feature_maps[b, c] is displayed as a heatmap.
        The target layer must output (B, C_out, H, W); vectors are rejected.
        Call after training: evaluation overwrites the model's forward caches.
    """

    def __init__(
        self, model, images, *, layer_index, c_out_indices=None,
        image_indices=None, plot_name=None, show=True, path=None,
    ):
        if not isinstance(show, bool):
            raise TypeError(format_type_error("show", show, "a bool"))
        if plot_name is not None and not isinstance(plot_name, str):
            raise TypeError(format_type_error("plot_name", plot_name, "a string or None"))
        if path is not None and not isinstance(path, (str, Path)):
            raise TypeError(format_type_error("path", path, "a string, Path, or None"))
        if isinstance(layer_index, bool) or not isinstance(layer_index, int):
            raise TypeError(format_type_error("layer_index", layer_index, "an integer"))
        if not hasattr(model, "layers"):
            raise TypeError(format_type_error("model", type(model).__name__, "a network with a layers sequence"))

        images = np.asarray(images, dtype=float)
        if images.ndim == 2:
            images = images[np.newaxis, np.newaxis, :, :]
        elif images.ndim == 3:
            images = images[np.newaxis, :, :, :]
        if images.ndim != 4 or any(size < 1 for size in images.shape):
            raise ValueError(format_value_error(
                "images shape", images.shape,
                "a non-empty (H, W), (C_in, H, W), or (B, C_in, H, W) shape"
            ))
        layers = list(model.layers)
        if not 0 <= layer_index < len(layers):
            raise ValueError(format_value_error(
                "layer_index", layer_index, f"an integer in [0, {len(layers)})"
            ))
        if image_indices is None:
            image_indices = list(range(images.shape[0]))
        else:
            try:
                image_indices = list(image_indices)
            except TypeError:
                raise TypeError(format_type_error(
                    "image_indices", image_indices, "an iterable of integer image indices"
                )) from None
        if len(image_indices) != images.shape[0]:
            raise ValueError(format_value_error(
                "image_indices length", len(image_indices), str(images.shape[0])
            ))
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in image_indices):
            raise TypeError(format_type_error("image_indices", image_indices, "integer image indices"))
        if any(i < 0 for i in image_indices):
            raise ValueError(format_value_error("image_indices", image_indices, "non-negative image indices"))

        features = images
        for layer in layers[:layer_index + 1]:
            features = layer(features)
        features = np.asarray(features)
        if features.ndim != 4 or any(size < 1 for size in features.shape):
            raise ValueError(format_value_error(
                "feature map shape", features.shape,
                "a non-empty (B, C_out, H, W) shape",
            ))
        if features.shape[0] != images.shape[0]:
            raise ValueError(format_value_error(
                "feature map batch size", features.shape[0], str(images.shape[0])
            ))
        channels = features.shape[1]
        if c_out_indices is None:
            c_out_indices = list(range(channels))
        else:
            try:
                c_out_indices = list(c_out_indices)
            except TypeError:
                raise TypeError(format_type_error(
                    "c_out_indices", c_out_indices, "an iterable of integer output channel indices"
                )) from None
        if not c_out_indices:
            raise ValueError(format_value_error(
                "c_out_indices", c_out_indices, "at least one output channel index"
            ))
        if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) for i in c_out_indices):
            raise TypeError(format_type_error(
                "c_out_indices", c_out_indices, "integer output channel indices"
            ))
        if any(not 0 <= i < channels for i in c_out_indices):
            raise ValueError(format_value_error(
                "c_out_indices", c_out_indices, f"integers in [0, {channels})"
            ))
        features = features[:, c_out_indices, :, :]
        self.feature_maps = features
        self.c_out_indices = c_out_indices
        self.plot_name = plot_name
        self.image_indices = image_indices
        self.layer_index = layer_index
        if not show and path is None:
            return

        import matplotlib.pyplot as plt

        batch, columns = features.shape[:2]
        fig, axes = plt.subplots(
            batch, columns, figsize=(4 * columns, 4 * batch), squeeze=False
        )
        try:
            for sample in range(batch):
                for column in range(columns):
                    ax = axes[sample, column]
                    title = f"x[{image_indices[sample]}] — Channel {c_out_indices[column]}"
                    im = ax.imshow(features[sample, column], cmap="viridis")
                    ax.axis("off")
                    fig.colorbar(im, ax=ax)
                    if plot_name is not None:
                        title = f"{plot_name} — {title}"
                    ax.set_title(title)
            fig.tight_layout()
            if path is not None:
                destination = Path(path)
                destination.parent.mkdir(parents=True, exist_ok=True)
                fig.savefig(destination, bbox_inches="tight")
            if show:
                plt.show()
        finally:
            plt.close(fig)
