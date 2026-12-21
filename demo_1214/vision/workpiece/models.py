from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class WorkpieceCandidate:
    object_id: str
    component_label: int
    frame_id: str
    bbox_px: list[int]
    mask_local: Any
    mask_offset_px: list[int]
    outer_contour_px: Any
    inner_contours_px: list[Any]
    contour_hierarchy: list[dict]
    hole_count: int
    geometry: dict
    geometry_model_id: str
    coordinate_frame: str
    workpiece_thickness_mm: float | None
    touches_image_border: bool
    touches_workspace_border: bool
    quality_status: str
    quality_flags: list[str] = field(default_factory=list)
    diagnostics: dict = field(default_factory=dict)
    class_id: int | None = None
    class_name: str | None = None
    classification_confidence: float | None = None
    pose: dict | None = None
    pose_confidence: float | None = None

    def to_jsonable(self) -> dict:
        d = asdict(self)
        px=d["geometry"].get("pixel",{})
        d.update({"material_area_px":px.get("material_area_px"),"outer_area_px2":px.get("outer_area_px2"),
                  "hole_areas_px2":px.get("hole_areas_px2"),"outer_perimeter_px":px.get("outer_perimeter_px"),
                  "inner_perimeters_px":[r.get("perimeter_px") for r in self.contour_hierarchy if r.get("is_hole")],
                  "centroid_material_px":px.get("material_centroid_px"),"centroid_outer_px":px.get("outer_centroid_px"),
                  "outer_contour_mm":d["geometry"].get("outer_contour_mm"),
                  "inner_contours_mm":d["geometry"].get("inner_contours_mm"),
                  "material_area_mm2":d["geometry"].get("material_area_mm2"),
                  "outer_perimeter_mm":d["geometry"].get("outer_perimeter_mm")})
        for key in ("mask_local",):
            value=d[key]
            d[key]={"shape":list(value.shape),"dtype":str(value.dtype),"encoding":"base64", "data":__import__('base64').b64encode(value.tobytes()).decode("ascii")}
        for key in ("outer_contour_px",):
            d[key]=d[key].tolist() if d[key] is not None else None
        d["inner_contours_px"]=[x.tolist() for x in d["inner_contours_px"]]
        return d
