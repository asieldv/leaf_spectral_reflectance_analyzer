import matplotlib.pyplot as plt
import numpy as np


def visualize_results(img, results, output_path="segmentation_results_manual.png"):
    """
    Visualizes segmentation results.
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    try:
        # Build false color composite (assuming channels are [NIR, R, G])
        fcc = np.stack([img[:, :, 0], img[:, :, 1], img[:, :, 2]], axis=2) / 255.0
        axes[0, 0].imshow(fcc)
        axes[0, 0].set_title("False Color (NIR, R, G)")
        axes[0, 0].axis("off")

        im = axes[0, 1].imshow(results["NDVI"], cmap="RdYlGn", vmin=-1, vmax=1)
        axes[0, 1].set_title("NDVI")
        axes[0, 1].axis("off")
        plt.colorbar(im, ax=axes[0, 1])

        im2 = axes[0, 2].imshow(results["NGRDI"], cmap="RdYlGn", vmin=-1, vmax=1)
        axes[0, 2].set_title("NGRDI")
        axes[0, 2].axis("off")
        plt.colorbar(im2, ax=axes[0, 2])

        axes[1, 0].imshow(results["Crop"], cmap="Greens")
        axes[1, 0].set_title("Crop Mask")
        axes[1, 0].axis("off")

        axes[1, 1].imshow(results["Soil"], cmap="Oranges")
        axes[1, 1].set_title("Soil Mask (Manual Annotation)")
        axes[1, 1].axis("off")

        # Create combined RGB overlay using boolean masks
        combined = np.zeros((img.shape[0], img.shape[1], 3), dtype=float)
        crop_mask = results["Crop"]
        soil_mask = results["Soil"]

        combined[..., 0][crop_mask] = 0.0
        combined[..., 1][crop_mask] = 1.0
        combined[..., 2][crop_mask] = 0.0

        combined[..., 0][soil_mask] = 0.8
        combined[..., 1][soil_mask] = 0.4
        combined[..., 2][soil_mask] = 0.0

        axes[1, 2].imshow(combined)
        axes[1, 2].set_title("Combined: Crop + Soil")
        axes[1, 2].axis("off")

        plt.tight_layout()
        plt.savefig(output_path, dpi=150)
    finally:
        plt.close(fig)

    return output_path
