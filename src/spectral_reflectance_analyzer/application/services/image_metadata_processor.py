from __future__ import annotations
import rasterio
import re

"""
Class to process image metadata.
"""


class ImageMetadataProcessor:

    @staticmethod
    def get_image_metadata(image_path: str) -> object:
        """
        Provide metadata contained int tab 'TIFFTAG_IMAGEDESCRIPTION'
        :param image_path:
        :return: object
        """
        with rasterio.open(image_path) as image:
            if image is not None:
                tags = image.tags()
                metadata = tags.get('TIFFTAG_IMAGEDESCRIPTION')
                print("Image metadata: \n" + metadata)
                return metadata
        return None

    @staticmethod
    def get_ils_config(image_path: object) -> list[int]:
        """
        Get the ILS config obtained by the sensor. Values are in the red, green, blue, NIR order.
        :param image_path:
        :return: an integers array
        """
        # Pattern to extract numbers between 'ILS:' and '.TEMP:'
        pattern = r"ILS:([\d\s]+)\.TEMP:"

        image_information = ImageMetadataProcessor.get_image_metadata(image_path)

        # Search pattern in stream
        match = re.search(pattern, image_information)

        # Return lights intensity for the channels
        return match.group(1).split() if match else None

    @staticmethod
    def get_light_intensity_of_channel(image_information: object, band_index: int) -> int:
        """
        Get light intensity got by the sensor for a specific channel
        :param band_index: Index of selected band
        :param image_information: Image metadata
        :return: int
        """

        # Pattern to extract the corresponding number in the 'ILS' section, according to band_index
        pattern = fr"ILS:(?:\d+ ){band_index}(\d+)"

        # Stream pattern search
        match = re.search(pattern, image_information)

        light_intensity = match.group(1) if match else None
        if light_intensity is None:
            print("Light intensity not found")
        else:
            print("Light intensity: " + light_intensity)

        return light_intensity

