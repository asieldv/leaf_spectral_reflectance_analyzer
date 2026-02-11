from __future__ import annotations
import configparser
from spectral_reflectance_analyzer.adapters.outbound.file_manager import FileManager
from spectral_reflectance_analyzer.application.use_cases.leaf_spectral_reflectance_processor import \
    LeafSpectralReflectanceProcessor


def execute(directory: str):
    spectral_analyzer = LeafSpectralReflectanceProcessor()
    spectral_analyzer.process_images(directory)
    print("FINISHED......")

def main():
    configparser.ConfigParser()

    directory = FileManager.load_extractions(
        #  Please change this path to your local directory. Images must be stored in 'extractions' folder inside the selected directory.
        "assign\\your\\local\\path\\here"
    )

    execute(directory)

if __name__ == '__main__':
    main()
