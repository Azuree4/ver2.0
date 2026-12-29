"""Image-scoped placement manifests referencing designs in the local library."""
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from design.local_placement import LocalPlacement
from design.text_generator import text_to_design


def layout_path(repository, image_path):
    key = sha256(str(Path(image_path).resolve()).casefold().encode()).hexdigest()[:24]
    return repository.root.parent / "layouts" / f"{key}.json"


def save_layout(repository, image_path, workpieces, assignments, placements, text_instances):
    entries = {}
    for wp in workpieces:
        key = wp.instance_id
        if key not in assignments or key not in placements:
            continue
        design_id = assignments[key]
        repository.save(design_id)
        entry = dict(design_id=design_id, class_name=wp.class_name, pose=asdict(placements[key]))
        if key in text_instances:
            meta = text_instances[key].metadata
            entry["text"] = {k: meta[k] for k in (
                "text", "font_path", "font_size_mm", "letter_spacing_mm", "line_spacing",
                "bold", "italic", "underline", "case", "alignment")}
        entries[key] = entry
    path = layout_path(repository, image_path)
    path.parent.mkdir(exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf8", dir=path.parent, delete=False) as file:
        json.dump(entries, file, ensure_ascii=False, indent=2, allow_nan=False)
    Path(file.name).replace(path)
    return path


def read_layout(repository, image_path, workpieces):
    path = layout_path(repository, image_path)
    if not path.exists():
        return {}
    entries = json.loads(path.read_text(encoding="utf8"))
    result = {}
    for wp in workpieces:
        entry = entries.get(wp.instance_id)
        if not entry or entry["class_name"] != wp.class_name:
            continue
        design_id = entry["design_id"]
        if design_id in repository.designs:
            text = text_to_design(**entry["text"]) if "text" in entry else None
            result[wp.instance_id] = design_id, LocalPlacement(**entry["pose"]), text
    return result
