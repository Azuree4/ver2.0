from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from design.design_model import RasterEngravingDesign, new_design_id


class RasterLoadError(ValueError):
    pass


def load_raster(
    path: str | Path,
    *,
    physical_size_mm: tuple[float, float] | None = None,
    dpi: tuple[float, float] | None = None,
) -> RasterEngravingDesign:
    """Load PNG/JPG pixels without resampling; physical size must be known or supplied."""
    source = Path(path)
    try:
        raw = source.read_bytes()
        with Image.open(source) as image:
            image.load()
            pixels = np.asarray(image).copy()
            mode = image.mode
            embedded_dpi = image.info.get("dpi")
    except (OSError, ValueError) as exc:
        raise RasterLoadError(f"Không đọc được raster {source}: {exc}") from exc
    if pixels.ndim not in (2, 3) or pixels.size == 0:
        raise RasterLoadError("Raster phải là ảnh 2D/3D không rỗng.")
    selected_dpi = dpi or embedded_dpi
    if physical_size_mm is None:
        if selected_dpi is None or len(selected_dpi) < 2:
            raise RasterLoadError(
                "Ảnh không có DPI vật lý; truyền physical_size_mm=(width_mm, height_mm)."
            )
        dpi_x, dpi_y = float(selected_dpi[0]), float(selected_dpi[1])
        if not np.isfinite([dpi_x, dpi_y]).all() or dpi_x <= 0 or dpi_y <= 0:
            raise RasterLoadError("DPI ảnh phải lớn hơn 0.")
        physical_size_mm = (
            pixels.shape[1] * 25.4 / dpi_x,
            pixels.shape[0] * 25.4 / dpi_y,
        )
    width_mm, height_mm = map(float, physical_size_mm)
    if width_mm <= 0 or height_mm <= 0 or not np.isfinite([width_mm, height_mm]).all():
        raise RasterLoadError("physical_size_mm phải gồm hai giá trị hữu hạn và dương.")
    normalized_dpi = None
    if selected_dpi is not None:
        normalized_dpi = (float(selected_dpi[0]), float(selected_dpi[1]))
        if not np.isfinite(normalized_dpi).all() or min(normalized_dpi) <= 0:
            normalized_dpi = None
    return RasterEngravingDesign(
        design_id=new_design_id(),
        name=source.stem,
        raster_data=pixels,
        physical_size_mm=(width_mm, height_mm),
        source_path=str(source),
        source_data=raw,
        image_mode=mode,
        dpi=normalized_dpi,
        metadata={
            "format": source.suffix.lower().lstrip("."),
            "pixel_size": (int(pixels.shape[1]), int(pixels.shape[0])),
            "units_normalized_to": "mm",
            "source_bytes_preserved": True,
        },
    )

def trace_logo(design):
    """Extract the foreground area and preserve its interior cutouts in mm."""
    import cv2
    from io import BytesIO
    from shapely.affinity import affine_transform
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    from design.design_model import VectorEngravingDesign

    image = Image.open(BytesIO(design.source_data)) if design.source_data else Image.fromarray(design.raster_data)
    with image:
        rgba = image.convert("RGBA")
        alpha = np.asarray(rgba.getchannel("A"))
        transparent = alpha.min() < 128 and alpha.max() > 128
        if transparent:
            gray = 255 - alpha
        else:
            paper = Image.new("RGBA", rgba.size, "white")
            paper.alpha_composite(rgba)
            gray = np.asarray(paper.convert("L"))
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    if not transparent:
        # White artwork on a dark background, or dark artwork on white paper.
        border = np.concatenate((mask[0], mask[-1], mask[:, 0], mask[:, -1]))
        if np.mean(border) > 127.5:
            mask = cv2.bitwise_not(mask)
    contours, tree = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    parts = []
    for i, contour in enumerate(contours):
        if tree[0, i, 3] >= 0 or len(contour) < 3:
            continue
        holes = []
        child = tree[0, i, 2]
        while child >= 0:
            if len(contours[child]) >= 3:
                holes.append(contours[child][:, 0, :])
            child = tree[0, child, 0]
        parts.append(Polygon(contour[:, 0, :], holes).buffer(0))
    if not parts:
        raise RasterLoadError("Image has no visible artwork")
    w, h = design.physical_size_mm
    rows, cols = gray.shape
    geometry = affine_transform(unary_union(parts), [w/cols, 0, 0, -h/rows, -w/2, h/2])
    geometry = affine_transform(geometry, design.transform_matrix)
    return VectorEngravingDesign(design.design_id, design.name, geometry, metadata={"format": "logo-outline"})
