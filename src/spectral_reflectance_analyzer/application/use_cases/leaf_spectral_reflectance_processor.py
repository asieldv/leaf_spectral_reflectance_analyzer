from spectral_reflectance_analyzer.adapters.outbound.segmentation.instance_segmentation import InstanceSegmentation
from spectral_reflectance_analyzer.domain.entities.image_info import ImageInfo
from spectral_reflectance_analyzer.application.use_cases.base_spectral_reflectance_processor import (
    BaseSpectralReflectanceProcessor,
)


class LeafSpectralReflectanceProcessor(BaseSpectralReflectanceProcessor):
    """
    Extract spectral reflectance from leaves.
    """
    def __init__(self):
        self.__segmenter__ = InstanceSegmentation()

    def __generate_reflectance_matrix__(self, root: str, file_name: str) -> dict:
        """
        Build the extractions and nir image paths, then obtain the reflectance matrix and the reflectance color map.
        :param root: Main directory that contain extraction and nir folders
        :param file_name: Current image to process
        :return: a reflectance matrix
        """
        segmented_image = self.__segmenter__.segment(root, file_name)
        segmented_image_path = self.__segmenter__.build_path(root, file_name)
        return self._generate_reflectance_matrix_common(
            root,
            file_name,
            segmented_image,
            segmented_image_path,
            self.__segmenter__,
        )

    def process_image(self, info: ImageInfo) -> object:
        return self.__generate_reflectance_matrix__(info.root, info.file_name)
