from __future__ import annotations
from spectral_reflectance_analyzer.domain.enums.module_type_enum import ModuleType
from spectral_reflectance_analyzer.domain.entities.image_info import ImageInfo
import numpy as np
import rasterio
import csv
import os

"""
Class to manage files
"""


class FileManager:

    @staticmethod
    def __load_images__(main_root, root_folder: str) -> dict:
        image_paths = []
        for root, directories, files in os.walk(root_folder):
            for file in files:
                file_name, extension = os.path.splitext(file)
                if extension == ".TIF":
                    image_info = ImageInfo(main_root, file_name)
                    path = os.path.join(root_folder, file)
                    image_paths.append(image_info)
        return image_paths

    @staticmethod
    def load_extractions(directory: str) -> dict:
        image_paths = []
        for root, directories, file in os.walk(directory):
            for directory in directories:
                if directory.endswith("extractions"):
                    extraction_path = os.path.join(root, directory)
                    paths = (FileManager.__load_images__(root, extraction_path))
                    image_paths.append(paths)
        return image_paths

    @staticmethod
    def remove_temporal_files(uploaded_images: dict) -> None:
        """
        :param uploaded_images: A dictionary with the uploaded images
        """
        for temp in uploaded_images:
            os.remove(temp)

    @staticmethod
    def save(type, image, root: str, generated_image_name: str) -> str:
        """
        :param type: provide the object used to save the file
        :param image:
        :param root: main dir
        :param generated_image_name:
        :return: generated_image_path
        """
        print(f"DEBUG: Attempting to save to root: {root}")
        if not os.path.exists(root):
            print(f"DEBUG: Creating directory: {root}")
            os.makedirs(root, exist_ok=True)
        
        generated_image_path = os.path.join(root, generated_image_name)
        print(f"DEBUG: Full output path: {generated_image_path}")
        FileManager.__process_according_type__(type, image, generated_image_path)
        return generated_image_path

    @staticmethod
    def __save_generated_graphics__(plt, file_path: str) -> str:
        """
        Save the generated figure in a temp file
        :param plt:
        :param file_path:
        :return: generated_graphics_path
        """
        print(f"DEBUG: Saving graphic to {file_path}")
        plt.savefig(file_path, format='png', dpi=150, bbox_inches='tight')
        return file_path

    @staticmethod
    def __save_segmented_image__(segmented_image: np.ndarray, file_path: str) -> str:
        """
        Save segmented image in a new file
        :param segmented_image:
        :param file_path:
        :return: file_path
        """
        print(f"DEBUG: Saving segmented image to {file_path}")
        with rasterio.open(file_path, 'w', driver='GTiff',
                           width=segmented_image.shape[2], height=segmented_image.shape[1],
                           count=3, dtype=segmented_image.dtype) as dst:
            dst.write(segmented_image)
        return file_path

    @staticmethod
    def __process_according_type__(type, object_used, file_path):
        handlers = {
            ModuleType.PLT: FileManager.__save_generated_graphics__,
            ModuleType.NP: FileManager.__save_segmented_image__
        }
        handler = handlers.get(type)
        if handler is None:
             print(f"DEBUG: No handler found for type: {type}. Available keys: {list(handlers.keys())}")
             return
        handler(object_used, file_path)

    @staticmethod
    def add_to_csv(file_path: str, data: dict):
        """
        Insert data into csv file
        :param file_path:
        :param data:
        """
        previously_created = True if os.path.exists(file_path) else False
        with open(file_path, 'a', newline='') as file:
            writer = csv.writer(file)
            if not previously_created:
                headers = ['file_name', 'ndvi', 'nir_ils_config', 'nir_min_reflectance', 'nir_max_reflectance', 'nir_mean_reflectance',
                           'nir_mode_reflectance',
                           'red_ils_config', 'red_min_reflectance', 'red_max_reflectance', 'red_mean_reflectance',
                           'red_mode_reflectance',
                           'green_ils_config', 'green_min_reflectance', 'green_max_reflectance',
                           'green_mean_reflectance', 'green_mode_reflectance']
                writer.writerow(headers)
            writer.writerow(data)
