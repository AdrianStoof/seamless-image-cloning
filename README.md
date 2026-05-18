# Seamless Image Cloning

This repository contains a Python implementation of Poisson-based seamless image cloning.

The goal of the project is to insert one image region into another image while creating smoother transitions between the inserted object and the background.

## Overview

Seamless image cloning is an image processing technique that blends a source image region into a target image. Instead of simply copying pixel values, the method uses gradient information and solves a sparse linear system to create smoother transitions at the boundary of the inserted region.

This project was originally developed as part of a university programming assignment in numerical mathematics. This repository contains a cleaned-up version prepared for portfolio purposes.

## Methods

The implementation includes:

- construction of discrete Laplace operators
- computation of image gradients
- Poisson-based image blending
- sparse matrix operations
- iterative solution of linear systems
- optional blending based on dominant source or target gradients

## Technologies

- Python
- NumPy
- SciPy
- scikit-image
- Matplotlib

## Repository Structure

```text
seamless-image-cloning/
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   └── seamless_cloning.py
└── examples/
    ├── input/
    │   ├── water_background.jpg
    │   └── bear_source.jpg
    └── output/
        ├── bear_in_water_direct.jpg
        ├── bear_in_water_without_div.jpg
        └── bear_in_water_with_div.jpg
```

## Requirements

Install the required Python packages with:

```bash
pip install -r requirements.txt
```

The `requirements.txt` file contains:

```text
numpy
scipy
matplotlib
scikit-image
```

## How to Run

The main implementation is located in:

```text
src/seamless_cloning.py
```

Each example uses two input images:

- a background image
- a source image that is inserted into the background

For the included example, the input images are:

```text
examples/input/water_background.jpg
examples/input/bear_source.jpg
```

Example usage:

```python
from src.seamless_cloning import Bild_Zeigen, Einfügen_ohne_Semlesscloning

# Show the sparsity pattern of the Laplace operator
Laplace_Operator_Zeigen(5, 7)

# Insert the bear into the water background using standard seamless cloning
Bild_Zeigen(
    "examples/input/water_background.jpg",
    "examples/input/bear_source.jpg",
    [20, 20],
    div=False
)

# Insert the bear using the gradient-based variant
Bild_Zeigen(
    "examples/input/water_background.jpg",
    "examples/input/bear_source.jpg",
    [20, 20],
    div=True
)
```

The coordinate parameter, for example `[20, 20]`, specifies the position at which the source image is inserted into the background image.

The optional parameter `div=True` uses a gradient-based variant that compares source and target gradients before blending.

## Example Output

This repository includes three output images for the bear-in-water example:

```text
examples/output/bear_in_water_direct.jpg
examples/output/bear_in_water_without_div.jpg
examples/output/bear_in_water_with_div.jpg

## Notes

The repository focuses on the implementation and numerical methods. It does not include the full original assignment text.

The code demonstrates how numerical linear algebra and sparse systems can be applied to an image processing problem.

## Topics

- numerical mathematics
- image processing
- Poisson blending
- sparse linear systems
- finite difference operators
- scientific computing with Python
```
