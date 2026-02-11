"""
This class store the main directory that contain extraction and nir folders, as well as the current file name
"""
class ImageInfo:
    def __init__(self, root, file_name):
        """
        :param root:
        :param file_name:
        """
        self.root = root
        self.file_name = file_name
    