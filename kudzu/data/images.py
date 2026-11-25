"""Image loading shared by training and inference."""
from PIL import Image, ImageOps

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_image(path):
    # Phone photos are often stored sideways with an EXIF rotation flag
    # instead of rotated pixels. exif_transpose applies the flag.
    with Image.open(path) as img:
        return ImageOps.exif_transpose(img).convert("RGB")
