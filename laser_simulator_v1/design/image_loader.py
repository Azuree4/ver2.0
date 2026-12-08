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
