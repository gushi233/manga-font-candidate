"""Shared preprocessing for the web reviewer and its real glyph evaluation."""

import numpy as np
from PIL import Image


def preprocess_web_image(image: Image.Image):
    """Apply aligned_desp and return the exact model input plus preview canvas."""
    pixels = np.asarray(image.convert("L"), dtype=np.float32)
    dark = np.pad(pixels < 220, 1)
    h, w = pixels.shape
    neighbors = sum(dark[y:y + h, x:x + w].astype(np.uint8)
                    for y in range(3) for x in range(3) if (y, x) != (1, 1))
    pixels = np.where((pixels >= 150) & (neighbors == 0), 255, pixels)
    pixels = np.minimum(pixels * (255 / 220), 255).astype(np.uint8)
    active = Image.fromarray(255 - pixels).getbbox()
    if not active:
        raise ValueError("选区没有检测到较暗的字形像素")
    glyph = Image.fromarray(pixels).crop(active)
    factor = 74 / max(glyph.size)
    glyph = glyph.resize(tuple(max(1, round(x * factor)) for x in glyph.size), Image.Resampling.LANCZOS)
    canvas = Image.new("L", (96, 96), 255)
    canvas.paste(glyph, ((96 - glyph.width) // 2, (96 - glyph.height) // 2))
    tensor = (255.0 - np.asarray(canvas, dtype=np.float32)) / 255.0
    return tensor, canvas


def preprocess_uta_training_image(image: Image.Image):
    """Mirror train_uta_glyph_model.RenderedGlyphs inference preprocessing."""
    resized = image.convert("L").resize((96, 96), Image.Resampling.BILINEAR)
    return (255.0 - np.asarray(resized, dtype=np.float32)) / 255.0
