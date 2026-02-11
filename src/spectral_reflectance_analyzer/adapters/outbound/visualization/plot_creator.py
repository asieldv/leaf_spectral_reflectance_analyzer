import matplotlib.pyplot as plt
import cv2
from typing import Tuple

class PlotCreator:

    @staticmethod
    def imshow(title: str, img, subplot_values: Tuple[int, int, int], axis_status: str) -> None:
        plt.subplot(*subplot_values)
        plt.title(title)
        plt.imshow(img)
        plt.axis(axis_status)