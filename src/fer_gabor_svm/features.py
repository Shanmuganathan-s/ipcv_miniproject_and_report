from typing import List

import cv2
import numpy as np

from .config import (
    GABOR_GAMMA,
    GABOR_KERNEL_SIZE,
    GABOR_LAMBDAS,
    GABOR_PSI,
    GABOR_SIGMAS,
    GABOR_THETAS,
)


def preprocess_face_image(image: np.ndarray) -> np.ndarray:
    resized = cv2.resize(image, (96, 96), interpolation=cv2.INTER_AREA)
    blurred = cv2.GaussianBlur(resized, (3, 3), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(blurred)
    return enhanced


def build_gabor_filter_bank() -> List[np.ndarray]:
    filters = []
    for sigma in GABOR_SIGMAS:
        for theta in GABOR_THETAS:
            for lambd in GABOR_LAMBDAS:
                kernel = cv2.getGaborKernel(
                    (GABOR_KERNEL_SIZE, GABOR_KERNEL_SIZE),
                    sigma=sigma,
                    theta=theta,
                    lambd=lambd,
                    gamma=GABOR_GAMMA,
                    psi=GABOR_PSI,
                    ktype=cv2.CV_32F,
                )
                filters.append(kernel)
    return filters


def extract_gabor_features(image: np.ndarray, filters: List[np.ndarray]) -> np.ndarray:
    feature_vector = []
    image = preprocess_face_image(image)

    for kernel in filters:
        response = cv2.filter2D(image, cv2.CV_32F, kernel)
        magnitude = np.abs(response)

        global_stats = [
            float(np.mean(magnitude)),
            float(np.std(magnitude)),
            float(np.max(magnitude)),
            float(np.mean(magnitude ** 2)),
        ]
        feature_vector.extend(global_stats)

        # Spatial pooling preserves where the expression texture appears.
        row_blocks = np.array_split(magnitude, 3, axis=0)
        for row_block in row_blocks:
            col_blocks = np.array_split(row_block, 3, axis=1)
            for block in col_blocks:
                feature_vector.extend(
                    [
                        float(np.mean(block)),
                        float(np.std(block)),
                    ]
                )

    return np.asarray(feature_vector, dtype=np.float32)
