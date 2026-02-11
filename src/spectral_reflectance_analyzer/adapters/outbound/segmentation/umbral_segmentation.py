from spectral_reflectance_analyzer.ports.outbound.image_segmentation_port import ImageSegmentation
import matplotlib.pyplot as plt
from spectral_reflectance_analyzer.adapters.outbound.visualization.plot_creator import PlotCreator as plot_creator
import numpy as np
import cv2

class UmbralSegmentation(ImageSegmentation):
    # HSV and LAB Ranges
    __lower_hsv__ = np.array([0, 0, 0])
    __upper_hsv__ = np.array([180, 150, 120])
    __lower_lab__ = np.array([0, 100, 100])
    __upper_lab__ = np.array([255, 140, 140])

    __instance__ = None

    def __new__(cls):
        if not cls.__instance__:
            cls.__instance__ = super().__new__(cls)
            cls.__instance__.__init__()
        return cls.__instance__

    def __get_image_with_alpha_channel(self, bgr_image: np) -> np:
        if bgr_image is None:
            raise FileNotFoundError(f"Wasn't possible to locate or read the image at: {bgr_image}")
        bgra_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2BGRA) if bgr_image.shape[2] == 3 else bgr_image.copy()
        return bgra_image

    def detect_shadows(self, image: np) -> np:
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        # Apply GaussianBlur to reduce noise
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)

        # Use a simple threshold to detect shadows (this may need tuning)
        _, shadow_mask = cv2.threshold(blurred, 50, 255, cv2.THRESH_BINARY_INV)

        # Clean the shadow mask
        kernel = np.ones((3, 3), np.uint8)
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_OPEN, kernel, iterations=1)
        shadow_mask = cv2.morphologyEx(shadow_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        return shadow_mask

    def segment(self, root: str, file_name: str):
        image_path = self.build_path(root, file_name)
        bgr_image = cv2.imread(image_path, cv2.IMREAD_UNCHANGED)
        bgra_image = self.__get_image_with_alpha_channel(bgr_image)
        rgb_image = cv2.cvtColor(bgra_image, cv2.COLOR_BGRA2RGBA)

        # Extract BGR Channels
        bgr_image_no_alpha = bgra_image[:, :, 0:3]

        hsv_image = cv2.cvtColor(bgr_image_no_alpha, cv2.COLOR_BGR2HSV)
        lab_image = cv2.cvtColor(bgr_image_no_alpha, cv2.COLOR_BGR2LAB)
        hsv_mask = cv2.inRange(hsv_image, self.__lower_hsv__, self.__upper_hsv__)
        lab_mask = cv2.inRange(lab_image, self.__lower_lab__, self.__upper_lab__)
        mask = cv2.bitwise_or(hsv_mask, lab_mask)

        # Morphological operations to clean the mask
        kernel = np.ones((3, 3), np.uint8)
        cleaned_mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        cleaned_mask = cv2.morphologyEx(cleaned_mask, cv2.MORPH_CLOSE, kernel, iterations=1)

        # Detect shadows
        shadow_mask = self.detect_shadows(bgr_image_no_alpha)

        # Combine masks: soil without shadow and soil with shadow
        soil_without_shadow = cv2.bitwise_and(cleaned_mask, cv2.bitwise_not(shadow_mask))
        soil_with_shadow = cv2.bitwise_and(cleaned_mask, shadow_mask)

        # Create images
        transparent_soil = rgb_image.copy()
        transparent_soil[soil_without_shadow == 0] = [0, 0, 0, 0]

        transparent_soil_shadow = rgb_image.copy()
        transparent_soil_shadow[soil_with_shadow == 0] = [0, 0, 0, 0]

        plt.subplot(2, 2, 1)
        plt.title('Original image')
        plt.imshow(rgb_image)
        plt.axis('off')

        plot_creator.imshow('Soil with shadow', transparent_soil_shadow, [2,2,2], "off")
        plot_creator.imshow('Soil without shadow', transparent_soil, [2, 2, 3], "off")
        plt.show()

        # Save images
        cv2.imwrite("transparent_soil.png", cv2.cvtColor(transparent_soil, cv2.COLOR_RGBA2BGRA))
        cv2.imwrite("transparent_soil_shadow.png", cv2.cvtColor(transparent_soil_shadow, cv2.COLOR_RGBA2BGRA))

        print("Images have been saved.")
        return transparent_soil, transparent_soil_shadow
