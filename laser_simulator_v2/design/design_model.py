from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from shapely import from_wkb
from shapely.geometry import GeometryCollection, box
from shapely.geometry.base import BaseGeometry


def new_design_id() -> str:
    return f"design-{uuid.uuid4().hex[:12]}"


def is_area_design(design):
    """The same white artwork is used for placement and scan generation."""
    return design.metadata.get("format") in {"text-outline", "logo-outline", "logo-text"}


@dataclass(slots=True)
class VectorEngravingDesign:
    """Vector engraving content represented by Shapely geometry in millimetres."""

    design_id: str
    name: str
    geometry: BaseGeometry = field(default_factory=GeometryCollection)
    source_path: str | None = None
    source_units: str = "mm"
    units: str = "mm"
    metadata: dict[str, Any] = field(default_factory=dict)
    kind: str = field(default="vector", init=False)

    @property
    def bbox_xyxy_mm(self) -> tuple[float, float, float, float]:
        if self.geometry is None or self.geometry.is_empty:
            raise ValueError("Vector design geometry đang rỗng.")
        return tuple(float(value) for value in self.geometry.bounds)


@dataclass(slots=True)
class RasterEngravingDesign:
    """Raster engraving data; source pixels are retained without destructive scaling."""

    design_id: str
    name: str
    raster_data: np.ndarray
    physical_size_mm: tuple[float, float]
    source_path: str | None = None
    source_data: bytes | None = None
    image_mode: str = "RGB"
    dpi: tuple[float, float] | None = None
    transform_matrix: tuple[float, float, float, float, float, float] = (
        1.0, 0.0, 0.0, 1.0, 0.0, 0.0
    )
    metadata: dict[str, Any] = field(default_factory=dict)
    kind: str = field(default="raster", init=False)
    units: str = field(default="mm", init=False)

    def __post_init__(self) -> None:
        self.raster_data = np.asarray(self.raster_data).copy()
        if self.raster_data.ndim not in (2, 3) or self.raster_data.size == 0:
            raise ValueError("Raster design phải chứa ảnh 2D/3D không rỗng.")
        width_mm, height_mm = map(float, self.physical_size_mm)
        if width_mm <= 0 or height_mm <= 0 or not np.isfinite([width_mm, height_mm]).all():
            raise ValueError("Kích thước raster theo mm phải hữu hạn và lớn hơn 0.")
        self.physical_size_mm = (width_mm, height_mm)
        if len(self.transform_matrix) != 6 or not np.isfinite(self.transform_matrix).all():
            raise ValueError("Ma trận raster phải có sáu hệ số hữu hạn.")
        a, b, d, e, _, _ = self.transform_matrix
        if abs(a * e - b * d) < 1e-12:
            raise ValueError("Ma trận raster không được suy biến.")

    @property
    def bbox_xyxy_mm(self) -> tuple[float, float, float, float]:
        width, height = self.physical_size_mm
        corners = np.array([
            [-width / 2, -height / 2, 1],
            [width / 2, -height / 2, 1],
            [width / 2, height / 2, 1],
            [-width / 2, height / 2, 1],
        ])
        a, b, d, e, xoff, yoff = self.transform_matrix
        matrix = np.array([[a, b, xoff], [d, e, yoff], [0, 0, 1]])
        points = (matrix @ corners.T).T[:, :2]
        return (
            float(points[:, 0].min()), float(points[:, 1].min()),
            float(points[:, 0].max()), float(points[:, 1].max()),
        )

    @property
    def physical_geometry_mm(self) -> BaseGeometry:
        min_x, min_y, max_x, max_y = self.bbox_xyxy_mm
        return box(min_x, min_y, max_x, max_y)


Design = VectorEngravingDesign | RasterEngravingDesign


class DesignRepository:
    """Small JSON/WKB design library; raster source bytes are saved as a sidecar asset."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.designs: dict[str, Design] = {}
        self._manifests: dict[str, Path] = {}

    def add(self, design: Design) -> None:
        if design.design_id in self.designs:
            raise ValueError(f"Design ID đã tồn tại: {design.design_id}")
        self.designs[design.design_id] = design

    def load_all(self) -> list[Design]:
        """Restore every valid saved design manifest from this repository."""
        loaded = []
        for manifest in sorted(self.root.glob("*.design.json")):
            try:
                loaded.append(self.load(manifest))
            except (OSError, ValueError, KeyError, TypeError):
                # Leave invalid files untouched so the user can inspect/recover them.
                continue
        return loaded

    def save(self, design_id: str) -> Path:
        design = self.designs[design_id]
        manifest = self.root / f"{design.design_id}.design.json"
        payload: dict[str, Any] = {
            "design_id": design.design_id,
            "name": design.name,
            "kind": design.kind,
            "source_path": design.source_path,
            "metadata": design.metadata,
        }
        if isinstance(design, VectorEngravingDesign):
            if design.geometry is None or design.geometry.is_empty:
                raise ValueError("Không thể lưu vector design rỗng.")
            payload.update({
                "source_units": design.source_units,
                "units": "mm",
                "geometry_wkb_hex": design.geometry.wkb_hex,
            })
        else:
            asset_suffix = Path(design.source_path or "").suffix.lower()
            if asset_suffix not in {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}:
                asset_suffix = ".png"
            asset = self.root / f"{design.design_id}.asset{asset_suffix}"
            if design.source_data is not None:
                asset.write_bytes(design.source_data)
            else:
                from PIL import Image

                Image.fromarray(design.raster_data).save(asset)
            payload.update({
                "asset": asset.name,
                "physical_size_mm": list(design.physical_size_mm),
                "image_mode": design.image_mode,
                "dpi": design.dpi,
                "transform_matrix": list(design.transform_matrix),
            })
        manifest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        self._manifests[design_id] = manifest
        return manifest

    def load(self, manifest: str | Path) -> Design:
        path = Path(manifest)
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("kind") == "vector":
            design: Design = VectorEngravingDesign(
                design_id=payload["design_id"],
                name=payload["name"],
                geometry=from_wkb(bytes.fromhex(payload["geometry_wkb_hex"])),
                source_path=payload.get("source_path"),
                source_units=payload.get("source_units", "mm"),
                metadata=payload.get("metadata", {}),
            )
        elif payload.get("kind") == "raster":
            from PIL import Image

            asset = path.parent / payload["asset"]
            raw = asset.read_bytes()
            with Image.open(asset) as image:
                pixels = np.asarray(image).copy()
                mode = image.mode
            design = RasterEngravingDesign(
                design_id=payload["design_id"],
                name=payload["name"],
                raster_data=pixels,
                physical_size_mm=tuple(payload["physical_size_mm"]),
                source_path=payload.get("source_path"),
                source_data=raw,
                image_mode=payload.get("image_mode", mode),
                dpi=None if payload.get("dpi") is None else tuple(payload["dpi"]),
                transform_matrix=tuple(payload.get("transform_matrix", (1, 0, 0, 1, 0, 0))),
                metadata=payload.get("metadata", {}),
            )
        else:
            raise ValueError("Manifest có kind design không được hỗ trợ.")
        self.designs[design.design_id] = design
        self._manifests[design.design_id] = path
        return design

    def delete(self, design_id: str) -> None:
        self.designs.pop(design_id, None)
        manifest = self._manifests.pop(design_id, None)
        if manifest is None or not manifest.exists():
            return
        try:
            payload = json.loads(manifest.read_text(encoding="utf-8"))
            asset_name = payload.get("asset")
            if asset_name:
                asset = (manifest.parent / asset_name).resolve()
                if asset.parent == manifest.parent.resolve() and asset.exists():
                    asset.unlink()
            manifest.unlink()
        except (OSError, ValueError, KeyError):
            # Keep malformed manifests/assets intact for manual recovery.
            return
