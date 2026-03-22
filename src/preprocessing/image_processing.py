"""Image processing utilities — binarization, deskewing, contrast enhancement."""

import cv2
import numpy as np
from PIL import Image


def pil_to_cv2(img: Image.Image) -> np.ndarray:
    """Convert PIL Image to OpenCV format (BGR)."""
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


def cv2_to_pil(img: np.ndarray) -> Image.Image:
    """Convert OpenCV image (BGR) to PIL Image."""
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))


def binarize(img: Image.Image, method: str = "otsu") -> Image.Image:
    """Apply binarization to an image.

    Args:
        img: Input PIL Image.
        method: 'otsu' or 'adaptive'.

    Returns:
        Binarized PIL Image.
    """
    cv_img = pil_to_cv2(img)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)

    if method == "otsu":
        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif method == "adaptive":
        binary = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 15, 10
        )
    else:
        raise ValueError(f"Unknown binarization method: {method}")

    return Image.fromarray(binary)


def deskew(img: Image.Image) -> Image.Image:
    """Deskew a document image by detecting and correcting rotation.

    Args:
        img: Input PIL Image.

    Returns:
        Deskewed PIL Image.
    """
    cv_img = pil_to_cv2(img)
    gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    gray = cv2.bitwise_not(gray)

    coords = np.column_stack(np.where(gray > 0))
    if len(coords) < 10:
        return img

    angle = cv2.minAreaRect(coords)[-1]
    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5:
        return img

    h, w = cv_img.shape[:2]
    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)
    rotated = cv2.warpAffine(
        cv_img, M, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )

    return cv2_to_pil(rotated)


def enhance_contrast(img: Image.Image, clip_limit: float = 2.0) -> Image.Image:
    """Enhance image contrast using CLAHE.

    Args:
        img: Input PIL Image.
        clip_limit: CLAHE clip limit.

    Returns:
        Contrast-enhanced PIL Image.
    """
    cv_img = pil_to_cv2(img)
    lab = cv2.cvtColor(cv_img, cv2.COLOR_BGR2LAB)
    l_channel, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)

    enhanced = cv2.merge([l_enhanced, a, b])
    result = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)

    return cv2_to_pil(result)


def preprocess_page(img: Image.Image, do_binarize: bool = False,
                    do_deskew: bool = True, do_enhance: bool = True) -> Image.Image:
    """Apply full preprocessing pipeline to a page image.

    Args:
        img: Input PIL Image.
        do_binarize: Whether to binarize.
        do_deskew: Whether to deskew.
        do_enhance: Whether to enhance contrast.

    Returns:
        Preprocessed PIL Image.
    """
    if do_deskew:
        img = deskew(img)
    if do_enhance:
        img = enhance_contrast(img)
    if do_binarize:
        img = binarize(img)
    return img


def crop_region(img: Image.Image, bbox: list[float]) -> Image.Image:
    """Crop a region from an image using percentage-based bounding box.

    Args:
        img: Input PIL Image.
        bbox: [top, left, bottom, right] as percentages (0-100).

    Returns:
        Cropped PIL Image.
    """
    w, h = img.size
    top, left, bottom, right = bbox
    crop_box = (
        int(left / 100 * w),
        int(top / 100 * h),
        int(right / 100 * w),
        int(bottom / 100 * h),
    )
    return img.crop(crop_box)
