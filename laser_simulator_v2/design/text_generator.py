from __future__ import annotations

from pathlib import Path
import re

from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.ttLib import TTFont
from shapely.affinity import scale, translate, skew
from shapely.geometry import box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from design.design_model import VectorEngravingDesign, new_design_id
from design.svg_loader import _parse_path_data, _rings_to_geometry


class TextGenerationError(ValueError):
    pass


def text_to_design(
    text: str,
    *,
    font_path: str | Path,
    font_size_mm: float,
    name: str | None = None,
    letter_spacing_mm: float = 0.0,
    line_spacing: float = 1.2,
    bold: bool = False,
    italic: bool = False,
    underline: bool = False,
    case: str = "Original",
    alignment: str = "Left",
    wrap_width_mm: float | None = None,
) -> VectorEngravingDesign:
    """Create reproducible vector text from a specified TrueType/OpenType font file."""
    if not text:
        raise TextGenerationError("Văn bản không được rỗng.")
    if font_size_mm <= 0 or letter_spacing_mm < 0 or line_spacing <= 0:
        raise TextGenerationError("Cỡ chữ/line spacing phải dương; letter spacing không âm.")
    path = Path(font_path)
    if not path.is_file():
        raise TextGenerationError(f"Không tìm thấy font file: {path}")
    try:
        font = TTFont(path, recalcBBoxes=False, recalcTimestamp=False)
        glyph_set = font.getGlyphSet()
        cmap = font.getBestCmap() or {}
        units_per_em = float(font["head"].unitsPerEm)
        hmtx = font["hmtx"].metrics
    except Exception as exc:
        raise TextGenerationError(f"Không đọc được outline font {path}: {exc}") from exc
    if units_per_em <= 0:
        raise TextGenerationError("Font unitsPerEm không hợp lệ.")

    scale_factor = float(font_size_mm) / units_per_em
    line_advance = float(font_size_mm) * float(line_spacing)
    x_cursor = 0.0
    y_cursor = 0.0
    glyph_geometries: list[BaseGeometry] = []
    missing = set()
    display = {"TT": str.upper, "tt": str.lower, "Tt": str.title}.get(case, str)(text)
    if wrap_width_mm is not None:
        def advance(char):
            glyph = cmap.get(ord(char), cmap.get(ord("?")))
            return hmtx.get(glyph, (units_per_em, 0))[0] * scale_factor + letter_spacing_mm

        wrapped = []
        for paragraph in display.split("\n"):
            line = ""
            width = 0.
            for token in re.findall(r"\s+|\S+", paragraph):
                token_width = sum(map(advance, token))
                if line and not token.isspace() and width + token_width - letter_spacing_mm > wrap_width_mm:
                    wrapped.append(line.rstrip())
                    line, width = "", 0.
                # Keep an oversized word intact. Placement scales the whole block to fit.
                line += token
                width += token_width
            wrapped.append(line.rstrip())
        display = "\n".join(wrapped)
    lines = []
    for character in display + "\n":
        if character == "\n":
            width = max(0, x_cursor - letter_spacing_mm)
            if underline and width:
                glyph_geometries.append(box(0, y_cursor - font_size_mm * .12,
                                            width, y_cursor - font_size_mm * .07))
            lines.append((unary_union(glyph_geometries), width))
            glyph_geometries = []
            x_cursor = 0
            y_cursor -= line_advance
            continue
        glyph_name = cmap.get(ord(character))
        if glyph_name is None:
            missing.add(character)
            glyph_name = cmap.get(ord("?"))
        if glyph_name is None:
            raise TextGenerationError(
                f"Font không có glyph cho ký tự {character!r} (hoặc fallback '?')."
            )
        pen = SVGPathPen(glyph_set)
        glyph_set[glyph_name].draw(pen)
        path_data = pen.getCommands()
        if path_data:
            subpaths = _parse_path_data(path_data, max(0.02 / scale_factor, 0.25))
            geometry = _rings_to_geometry(subpaths, "nonzero")
            if not geometry.is_empty:
                geometry = scale(
                    geometry, xfact=scale_factor, yfact=scale_factor, origin=(0, 0)
                )
                if bold:
                    geometry = geometry.buffer(font_size_mm * .022)
                if italic:
                    geometry = skew(geometry, xs=12, origin=(0, 0))
                geometry = translate(geometry, xoff=x_cursor, yoff=y_cursor)
                glyph_geometries.append(geometry)
        advance = hmtx.get(glyph_name, (units_per_em, 0))[0] * scale_factor
        x_cursor += advance + letter_spacing_mm
    font.close()
    if all(line.is_empty for line, _ in lines):
        raise TextGenerationError("Văn bản không tạo được outline vector có diện tích.")
    max_width = max(width for _, width in lines)
    fraction = {"Left": 0, "Center": .5, "Right": 1}[alignment]
    geometry = unary_union([translate(line, xoff=(max_width - width) * fraction)
                            for line, width in lines])
    if geometry.is_empty:
        raise TextGenerationError("Outline chữ bị rỗng sau khi ghép glyph.")
    return VectorEngravingDesign(
        design_id=new_design_id(),
        name=name or text,
        geometry=geometry,
        source_path=str(path),
        source_units="font-units",
        metadata={
            "format": "text-outline",
            "text": text,
            "wrap_width_mm": wrap_width_mm,
            "bold": bold, "italic": italic, "underline": underline,
            "case": case, "alignment": alignment,
            "font_path": str(path),
            "font_size_mm": float(font_size_mm),
            "letter_spacing_mm": float(letter_spacing_mm),
            "line_spacing": float(line_spacing),
            "missing_glyphs": sorted(missing),
            "units_normalized_to": "mm",
        },
    )
