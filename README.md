Multispectral Near Infrared Image Processing System for Spectral Reflectance Analysis of Soybean Leaves
===
Abstract: This Python system is designed to process multispectral images of soybean leaves on clay soils with different moisture levels. The main objective is to extract the spectral information of each pixel, obtain the minima, maxima, averages and modes of each image, as well as the incident light captured by the camera sensor to store them in CSV format for later statistical analysis. Through this analysis, we seek to understand how the spectral reflectance of soybean leaves is affected by different soil moisture conditions. It should be noted that the images for this experiment were taken guaranteeing uniformity in terms of distances and angles between the lens, the leaf and the soil samples. For the experiment, 20 soil-background trays were assigned to five soil-moisture treatment groups, with four trays per treatment. All trays were measured beneath the same attached soybean leaf on two measurement days, with 10 technical images acquired per tray and day, yielding 400 images in total. Thus, the trays—not the individual images—were the experimental units, whereas the images were technical replicates. In addition to estimating spectral reflectance, the system generates visual representations of leaf spectral reflectance.

## Install & Dependence
- matplotlib~=3.8.4
- numpy~=1.26.4
- rasterio~=1.3.10
- opencv-python~=4.10.0.84
- detectron2~=0.6
- tqdm~=4.66.4
- pycocotools~=2.0.8
- iopath~=0.1.9
- pillow~=10.4.0
- omegaconf~=2.3.0
- yaml~=0.2.5
- pyyaml~=6.0.1
- fvcore~=0.1.5.post20221221
- tabulate~=0.9.0
- torchvision~=0.19.0
- packaging~=24.1
- setuptools~=69.5.1
- termcolor~=2.4.0
- cloudpickle~=3.0.0
- cryptography~=42.0.5
- requests~=2.31.0
- dataclasses~=0.8
- sympy~=1.12
- typing_extensions~=4.11.0
- networkx~=3.3
- urllib3~=2.1.0
- tensorboard~=2.17.0
- click~=8.1.7
- mpmath~=1.3.0
- conda~=24.7.1
- colorama~=0.4.6
- filelock~=3.13.1
- fsspec~=2024.6.1
- jinja2~=3.1.4
- wheel~=0.41.2
- distro~=1.8.0
- werkzeug~=3.0.3
- zlib~=1.2.13
- six~=1.16.0
