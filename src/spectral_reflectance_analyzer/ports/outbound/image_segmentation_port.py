import os
from abc import ABC, abstractmethod


class ImageSegmentation(ABC):
    def build_path(self, root: str, file_name: str) -> str:
        """
            :param root:
            :param file_name:
        """
        image_path = os.path.join(root, "extractions", file_name) + ".TIF"
        if not os.path.exists(image_path):
            raise ValueError("Invalid path: " + image_path)
        return image_path

    @abstractmethod
    def segment(self, root: str, filename: str):
        pass
