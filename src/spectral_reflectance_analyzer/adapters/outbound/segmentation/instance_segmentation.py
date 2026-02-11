from spectral_reflectance_analyzer.ports.outbound.image_segmentation_port import ImageSegmentation
from spectral_reflectance_analyzer.adapters.outbound.file_manager import FileManager as file_manager
from spectral_reflectance_analyzer.domain.enums.module_type_enum import ModuleType
from detectron2.engine import DefaultPredictor
from detectron2.config import get_cfg
from typing import Final
from pathlib import Path
import numpy as np
import rasterio
import os.path
import cv2


def __print_segmentation_info__(outputs: np.ndarray):
    instances = outputs["instances"].to("cpu")
    scores = instances.scores.tolist()
    boxes = instances.pred_boxes.tensor.tolist()
    classes = instances.pred_classes.tolist()

    for score, box, cls in zip(scores, boxes, classes):
        print(f"Score: {score:.2f}, Class: {cls}, Box: {box}")


def __leaf_criteria_were_met__(mask: np.ndarray):
    return mask.sum() > 0.5 * mask.size


class InstanceSegmentation(ImageSegmentation):

    __instance__ = None
    __project_root__: Final = Path(__file__).resolve().parents[5]
    __models_root__: Final = __project_root__ / "resources" / "models"
    __configuration_file_path__: Final = str(__models_root__ / "mask_r_cnn" / "mask_rcnn_R_50_FPN_3x.yaml")
    __model_path__: Final = str(__models_root__ / "mask_r_cnn" / "model.pth")
    __predictor__ = None
    __model_device__ = "cpu"

    def __init__(self):
        self.__configure__()

    def __new__(cls):
        if not cls.__instance__:
            cls.__instance__ = super().__new__(cls)
            cls.__instance__.__init__()
        return cls.__instance__

    @classmethod
    def get_instance(cls):
        return cls.__instance__

    def __configure__(self):
        cfg = get_cfg()
        cfg.merge_from_file(self.__configuration_file_path__)
        cfg.MODEL.WEIGHTS = self.__model_path__
        cfg.MODEL.DEVICE = self.__model_device__
        cfg.MODEL.ROI_HEADS.NUM_CLASSES = 1

        self.__predictor__ = DefaultPredictor(cfg)

    def segment(self, root: str, file_name: str, combine_masks: bool = True):
        """
        Segments a multispectral image using instance segmentation masks.

        :param root: Root directory where the image is located
        :param file_name: Name of the image file without extension
        :param combine_masks: Whether to combine all instance masks (True) or use only the first mask (False)
        :return: Path to the saved segmented image
        """
        # Build the full path to the image
        image_path = self.build_path(root, file_name)

        # Read the multispectral image
        multispectral_image = self.__read_multispectral_image__(image_path)

        # Get the number of bands in the multispectral image
        num_bands = multispectral_image.shape[0]

        # Get segmentation information (includes predicted masks)
        outputs = self.__get_segmentation_info__(image_path)

        # Get predicted masks from the segmentation model
        predicted_masks = outputs["instances"].pred_masks.to("cpu").numpy()

        if len(predicted_masks) == 0:
            print("No instances were detected in the image.")
            # Return empty or original image based on application needs
            return None

        # Create a combined mask or use only the first mask
        if combine_masks and len(predicted_masks) > 1:
            # Combine all masks with logical OR
            result_mask = np.zeros_like(predicted_masks[0], dtype=np.uint8)
            for mask in predicted_masks:
                result_mask = np.logical_or(result_mask, mask).astype(np.uint8)
            print(f"Combined {len(predicted_masks)} instance masks.")
        else:
            # Use only the first mask
            result_mask = predicted_masks[0].astype(np.uint8)
            print(f"Using 1 mask out of {len(predicted_masks)} detected instances.")

        # Expand the mask to match the number of bands in the multispectral image
        mask_expanded = np.repeat(result_mask[np.newaxis, :, :], num_bands, axis=0)
        print(f"Mask shape: {mask_expanded.shape}")

        # Apply the expanded mask to the multispectral image
        segmented_image = multispectral_image * mask_expanded
        print(f"Segmented image shape: {segmented_image.shape}, type: {segmented_image.dtype}")

        # Create directory if it doesn't exist
        directory_path = os.path.join(root, "segmented")
        os.makedirs(directory_path, exist_ok=True)

        # Save the segmented image
        result_path = file_manager.save(ModuleType.NP, segmented_image, directory_path, file_name + ".TIF")
        print(f"Segmented image saved to: {result_path}")

        return result_path

    def __merge_masks__(self, leaf_mask: np.ndarray, clip_mask=None) -> np.ndarray:
        """
        This method verify the presence of leaf and clip masks and merge it into a new result mask
        :param leaf_mask:
        :param clip_mask:
        :return: result mask
        """
        if leaf_mask is None:
            raise Exception("No leaf mask was obtained.")

        if clip_mask is not None:
            # Invert clip mask
            inverted_clip_mask = cv2.bitwise_not(clip_mask)

            # Combine masks
            result_mask = cv2.bitwise_and(leaf_mask, inverted_clip_mask)
            print("Mask dimensions" + str(result_mask.shape))
        else:
            result_mask = leaf_mask
        return result_mask

    def __get_segmentation_info__(self, image_path: str) -> np.ndarray:
        np_array_image = cv2.imread(image_path)
        outputs = self.__predictor__(np_array_image)
        __print_segmentation_info__(outputs)
        return outputs

    def __read_multispectral_image__(self, image_path: str) -> np.ndarray:
        with rasterio.open(image_path) as src:
            multispectral_image = src.read()
            print("Multispectral shape information: " + str(multispectral_image.shape))
        return multispectral_image
