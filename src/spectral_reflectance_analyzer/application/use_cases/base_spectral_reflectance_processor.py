from __future__ import annotations
from abc import ABC, abstractmethod

from spectral_reflectance_analyzer.adapters.outbound.segmentation.umbral_segmentation import UmbralSegmentation
from spectral_reflectance_analyzer.application.services.image_processor import MultispectralProcessor
from spectral_reflectance_analyzer.domain.entities.image_info import ImageInfo
from spectral_reflectance_analyzer.domain.enums.band_enum import Band
from PIL import Image


class BaseSpectralReflectanceProcessor(ABC):
    # Create an instance of the MultispectralImagesProcessor class
    __processor__ = MultispectralProcessor()

    def process_images(self, images: list[list[ImageInfo]]) -> list[object]:
        """
        Process a batch of images and return any per-image results.
        """
        results = []
        for group in images:
            for info in group:
                try:
                    results.append(self.process_image(info))
                except FileNotFoundError as e:
                    print(f"Skipping image {info.file_name} due to error: {e}")
                except Exception as e:
                    print(f"Error processing image {info.file_name}: {e}")
        return results

    @abstractmethod
    def process_image(self, info: ImageInfo) -> object:
        pass

    @abstractmethod
    def __generate_reflectance_matrix__(self, root: str, file_name: str) -> dict:
        pass

    def _generate_reflectance_matrix_common(
        self,
        root: str,
        file_name: str,
        segmented_image: object,
        segmented_image_path: str,
        segmenter: object,
    ) -> dict:
        image = Image.open(segmented_image_path)
        width, height = image.size if (segmenter is UmbralSegmentation) else (10, 8)

        reflectance_matrix = self.__processor__.get_reflectance_matrix(root, file_name, segmented_image)
        self.__processor__.generate_color_map(
            root,
            reflectance_matrix[Band.NIR.value - 1],
            file_name + ".png",
            width,
            height,
        )
        return reflectance_matrix
