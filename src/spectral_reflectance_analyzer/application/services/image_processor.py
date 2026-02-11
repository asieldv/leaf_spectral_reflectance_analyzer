from __future__ import annotations
from spectral_reflectance_analyzer.application.services.image_metadata_processor import ImageMetadataProcessor as imp
from spectral_reflectance_analyzer.domain.enums.ils_config import IlsConfig
from spectral_reflectance_analyzer.adapters.outbound.file_manager import FileManager as file_manager
from spectral_reflectance_analyzer.domain.enums.module_type_enum import ModuleType
from spectral_reflectance_analyzer.domain.enums.band_enum import Band
from typing import Final, Callable, Any
from scipy import stats

import matplotlib.pyplot as plt
import numpy as np
import rasterio
import os.path

"""
Class to process multispectral images.
"""
class MultispectralProcessor:
    __bands__: Final = [Band.NIR, Band.RED, Band.GREEN]
    __bands_ils__: Final = [IlsConfig.NIR, IlsConfig.RED, IlsConfig.GREEN]
    # __scale_factor__: Final = [0.226, 0.232, 0.232]

    """
    Band value function. Convert the band as a numpy array.
    """
    __band_value__: Callable[[int, rasterio], list[int]] = \
        lambda self, band, src: src.read(band).astype(float)

    """
    ILs correction function.
    """
    __ils_correction__: Callable[[Any, rasterio, list[int]], int] = \
        lambda self, band, ils_config_value: band / ils_config_value

    def __process_bands__(self, src: rasterio, ils_config: list[int]) -> dict:
        """
        Read NIR, Red, Green bands as a numpy array and apply ILS correction.
        :param src: Rasterio dataset object.
        :param ils_config: ILS configuration for each band
        :return: a dictionary containing the band values.
        """
        bands_dict = {}
        for band in self.__bands__:
            actual_band = self.__band_value__(band.value, src)
            ils_config_value = int(ils_config[band.value-1])
            bands_dict[band.name] = self.__ils_correction__(actual_band, ils_config_value)
        return bands_dict

    def __generate_reflectance_matrix__(self, bands: dict, normalize_together: bool = False,
                                        fill_nan: float = 0.0) -> np.ndarray:
        """
        Get the reflectance matrix for each band, normalize it, and handle NaN values.

        :param bands: A dictionary containing the band values.
        :param normalize_together: If True, normalize all bands together instead of individually.
        :param fill_nan: Value to replace NaN values with (default: 0.0).
        :return: a NumPy array with the normalized reflectance matrix without NaN values.
        """
        # Extract band names and values
        band_names = list(bands.keys())
        band_values_list = [bands[name] for name in band_names]

        # Check if there are any bands
        if not band_values_list:
            return np.array([])

        # Validate that all bands have the same dimensions
        first_shape = band_values_list[0].shape
        if not all(b.shape == first_shape for b in band_values_list):
            raise ValueError("All bands must have the same dimensions")

        # Stack bands into a 3D array (bands, height, width)
        band_values = np.stack(band_values_list, axis=0)
        num_bands = band_values.shape[0]

        # Create a copy to avoid modifying the original data
        reflectance_matrix = band_values.copy()

        # Get machine epsilon for the data type
        epsilon = np.finfo(reflectance_matrix.dtype).eps

        # Replace NaN values with the specified fill value
        nan_mask = np.isnan(reflectance_matrix)
        reflectance_matrix = np.where(nan_mask, fill_nan, reflectance_matrix)

        # Create array for normalized values
        normalized_reflectance_matrix = np.zeros_like(reflectance_matrix, dtype=np.float32)

        if normalize_together:
            # Normalize all bands together
            min_value = np.min(reflectance_matrix)
            max_value = np.max(reflectance_matrix)

            range_value = max_value - min_value

            if range_value > epsilon:
                normalized_reflectance_matrix = (reflectance_matrix - min_value) / range_value
            else:
                normalized_reflectance_matrix = np.zeros_like(reflectance_matrix)
        else:
            # Normalize each band individually
            for i in range(num_bands):
                band_slice = reflectance_matrix[i, :, :]

                min_value_band = np.min(band_slice)
                max_value_band = np.max(band_slice)

                range_band = max_value_band - min_value_band

                # Only normalize if the range is significant
                if range_band > epsilon:
                    # Normalize to range [0, 1]
                    normalized_slice = (band_slice - min_value_band) / range_band
                    normalized_reflectance_matrix[i, :, :] = normalized_slice
                else:
                    # If range is too small, just use zeros
                    normalized_reflectance_matrix[i, :, :] = np.zeros_like(band_slice)

        return normalized_reflectance_matrix

    def get_reflectance_matrix(self, root: str, file_name: str, multispectral_image: str,
                               segmentation_mask=None) -> object:
        """
        Get the reflectance matrix for each band and calculate statistics excluding background pixels.

        :param root: Root directory path
        :param file_name: Base file name without extension
        :param multispectral_image: Path to the multispectral image
        :param segmentation_mask: Optional segmentation mask. If None, will try to load from default location.
        :return: normalized reflectance matrix
        """
        extraction_image_path = os.path.join(root, "extractions", file_name) + ".TIF"
        ils_config = imp.get_ils_config(extraction_image_path)

        # If no segmentation mask is provided, try to load it from the expected location
        if segmentation_mask is None:
            segmentation_mask_path = os.path.join(root, "segmented", file_name + ".TIF")
            if os.path.exists(segmentation_mask_path):
                with rasterio.open(segmentation_mask_path) as mask_src:
                    # Read the mask - assuming first band contains the mask
                    segmentation_mask = mask_src.read(1)
                    # Convert to binary mask (any non-zero value is considered part of the segmentation)
                    segmentation_mask = (segmentation_mask > 0).astype(np.uint8)
                    print(f"Loaded segmentation mask from {segmentation_mask_path}")
            else:
                print(f"Warning: No segmentation mask found at {segmentation_mask_path}. Using all pixels.")
                segmentation_mask = None

        # Open the multispectral image with rasterio
        with rasterio.open(multispectral_image) as src:
            # Get the total bands in the image
            bands_counter = src.count
            print("Total bands: " + str(bands_counter))

            # Process the bands
            bands_dict = self.__process_bands__(src, ils_config)

            # Get the normalized reflectance matrix for each band
            normalized_reflectance_matrix = self.__generate_reflectance_matrix__(bands_dict)

            # If we have a valid segmentation mask, ensure it has the same shape as our bands
            if segmentation_mask is not None:
                # Check if the shape matches the bands
                band_shape = normalized_reflectance_matrix[0].shape
                if segmentation_mask.shape != band_shape:
                    # Resize if needed
                    print(f"Resizing mask from {segmentation_mask.shape} to {band_shape}")
                    from skimage.transform import resize
                    segmentation_mask = resize(segmentation_mask, band_shape, order=0, preserve_range=True).astype(
                        np.uint8)

            # Function to calculate statistics excluding background pixels
            def calculate_masked_stats(band_data, mask=None):
                if mask is not None:
                    # Apply mask (only consider pixels where mask > 0)
                    valid_pixels = band_data[mask > 0]
                    if len(valid_pixels) == 0:
                        return 0, 0, 0, 0  # Return zeros if no valid pixels
                    return (
                        np.min(valid_pixels),
                        np.max(valid_pixels),
                        np.mean(valid_pixels),
                        stats.mode(valid_pixels.flatten())[0]
                    )
                else:
                    # If no mask, use all pixels
                    return (
                        np.min(band_data),
                        np.max(band_data),
                        np.mean(band_data),
                        stats.mode(band_data.flatten())[0]
                    )

            # Calculate statistics for each band, excluding background pixels
            nir_min, nir_max, nir_mean, nir_mode = calculate_masked_stats(
                normalized_reflectance_matrix[Band.NIR.value - 1], segmentation_mask)

            red_min, red_max, red_mean, red_mode = calculate_masked_stats(
                normalized_reflectance_matrix[Band.RED.value - 1], segmentation_mask)

            green_min, green_max, green_mean, green_mode = calculate_masked_stats(
                normalized_reflectance_matrix[Band.GREEN.value - 1], segmentation_mask)

            # Print statistics for verification
            print(f"NIR Band Statistics (masked): Min={nir_min:.4f}, Max={nir_max:.4f}, Mean={nir_mean:.4f}")
            print(f"RED Band Statistics (masked): Min={red_min:.4f}, Max={red_max:.4f}, Mean={red_mean:.4f}")
            print(f"GREEN Band Statistics (masked): Min={green_min:.4f}, Max={green_max:.4f}, Mean={green_mean:.4f}")
            ndvi_mean = 0
            # If we have valid NIR and RED bands, calculate NDVI
            if Band.NIR.value <= len(normalized_reflectance_matrix) and Band.RED.value <= len(
                    normalized_reflectance_matrix):
                nir_band = normalized_reflectance_matrix[Band.NIR.value - 1]
                red_band = normalized_reflectance_matrix[Band.RED.value - 1]

                # Calculate NDVI safely (avoid division by zero)
                eps = np.finfo(float).eps
                ndvi = np.where(
                    (nir_band + red_band) > eps,
                    (nir_band - red_band) / (nir_band + red_band),
                    0
                )
                # plt.figure(figsize=(10, 10))
                # plt.imshow(ndvi, cmap='RdYlGn', vmin=-1, vmax=1)
                path = os.path.join(root, "ndvi")
                if not os.path.isdir(path):
                    os.mkdir(path)
                # generated_image_path = os.path.join(root, path)
                # FileManager.__process_according_type__(ModuleType.PLT, ndvi, generated_image_path)
                generated_image_path = os.path.join(path, file_name+".png")
                self.__save_ndvi_image__(ndvi, generated_image_path)

                # Calculate NDVI statistics with mask
                if segmentation_mask is not None:
                    valid_ndvi = ndvi[segmentation_mask > 0]
                    if len(valid_ndvi) > 0:
                        ndvi_mean = np.mean(valid_ndvi)
                        print(f"NDVI Mean (masked): {ndvi_mean:.4f}")

            # Prepare data for CSV export
            data = [
                file_name,
                ndvi_mean,

                ils_config[0],
                nir_min,
                nir_max,
                nir_mean,
                nir_mode,

                ils_config[1],
                red_min,
                red_max,
                red_mean,
                red_mode,

                ils_config[2],
                green_min,
                green_max,
                green_mean,
                green_mode
            ]

            csv_file_path = os.path.join(root, "data.csv")
            file_manager.add_to_csv(csv_file_path, data)

        return normalized_reflectance_matrix

    def get_normalized_reflectance_matrix(
        self,
        root: str,
        file_name: str,
        multispectral_image: str,
    ) -> np.ndarray:
        """
        Get the normalized reflectance matrix without writing side effects.
        """
        extraction_image_path = os.path.join(root, "extractions", file_name) + ".TIF"
        ils_config = imp.get_ils_config(extraction_image_path)

        with rasterio.open(multispectral_image) as src:
            bands_dict = self.__process_bands__(src, ils_config)
            normalized_reflectance_matrix = self.__generate_reflectance_matrix__(bands_dict)

        return normalized_reflectance_matrix

    def add_reflectance_stats_to_csv(
        self,
        root: str,
        file_name: str,
        reflectance_matrix: np.ndarray,
        segmentation_mask: np.ndarray,
        csv_file_name: str,
    ) -> None:
        """
        Calculate reflectance statistics for a masked region and append them to a CSV file.
        """
        extraction_image_path = os.path.join(root, "extractions", file_name) + ".TIF"
        ils_config = imp.get_ils_config(extraction_image_path)

        def calculate_masked_stats(band_data, mask=None):
            if mask is not None:
                valid_pixels = band_data[mask > 0]
                if len(valid_pixels) == 0:
                    return 0, 0, 0, 0
                return (
                    np.min(valid_pixels),
                    np.max(valid_pixels),
                    np.mean(valid_pixels),
                    stats.mode(valid_pixels.flatten())[0]
                )
            return (
                np.min(band_data),
                np.max(band_data),
                np.mean(band_data),
                stats.mode(band_data.flatten())[0]
            )

        nir_min, nir_max, nir_mean, nir_mode = calculate_masked_stats(
            reflectance_matrix[Band.NIR.value - 1], segmentation_mask)
        red_min, red_max, red_mean, red_mode = calculate_masked_stats(
            reflectance_matrix[Band.RED.value - 1], segmentation_mask)
        green_min, green_max, green_mean, green_mode = calculate_masked_stats(
            reflectance_matrix[Band.GREEN.value - 1], segmentation_mask)

        ndvi_mean = 0
        nir_band = reflectance_matrix[Band.NIR.value - 1]
        red_band = reflectance_matrix[Band.RED.value - 1]
        eps = np.finfo(float).eps
        ndvi = np.where(
            (nir_band + red_band) > eps,
            (nir_band - red_band) / (nir_band + red_band),
            0
        )
        valid_ndvi = ndvi[segmentation_mask > 0] if segmentation_mask is not None else ndvi.flatten()
        if len(valid_ndvi) > 0:
            ndvi_mean = np.mean(valid_ndvi)

        data = [
            file_name,
            ndvi_mean,

            ils_config[0],
            nir_min,
            nir_max,
            nir_mean,
            nir_mode,

            ils_config[1],
            red_min,
            red_max,
            red_mean,
            red_mode,

            ils_config[2],
            green_min,
            green_max,
            green_mean,
            green_mode
        ]

        csv_file_path = os.path.join(root, csv_file_name)
        file_manager.add_to_csv(csv_file_path, data)

    def __save_ndvi_image__(self, ndvi, generated_image_path):
        """
        Guardar la imagen de NDVI

        Parámetros:
        - ndvi: Matriz de valores NDVI
        - generated_image_path: Ruta completa para guardar la imagen
        """
        # Crear la figura
        plt.figure(figsize=(10, 10))

        # Crear el mapa de calor de NDVI
        plt.imshow(ndvi, cmap='jet', vmin=-1, vmax=1)

        # Añadir barra de color
        plt.colorbar(label='NDVI')

        # Título y etiquetas
        plt.title('Mapa de Índice de Vegetación de Diferencia Normalizada (NDVI)')
        plt.xlabel('Columnas')
        plt.ylabel('Filas')

        # Asegurarse de que el directorio exista
        os.makedirs(os.path.dirname(generated_image_path), exist_ok=True)

        # Guardar la imagen
        plt.savefig(generated_image_path, dpi=150, bbox_inches='tight')

        # Cerrar la figura para liberar memoria
        plt.close()

        print(f"Imagen NDVI guardada en: {generated_image_path}")

    def generate_color_map(
        self,
        root: str,
        reflectance_matrix: np.ndarray,
        file_name: str,
        width: float,
        height: float,
        vmin: float | None = None,
        vmax: float | None = None,
    ):
        """
        :param root:
        :param reflectance_matrix:
        :param file_name:
        """
        plt.figure(figsize=(width, height))
        plt.imshow(reflectance_matrix, cmap='jet', vmin=vmin, vmax=vmax)
        plt.colorbar(label = str("Reflectance level"))
        plt.title("NIR spectral reflectance map")
        root = os.path.join(root, "processed")
        file_manager.save(ModuleType.PLT, plt, root, file_name)
        plt.close()


