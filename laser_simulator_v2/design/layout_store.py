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


def layer_keys(instance_id):
    return instance_id, instance_id + "::2"


def owner_id(key):
    return key.removesuffix("::2")


def save_layout(repository, image_path, workpieces, assignments, placements, text_instances, *, only_id=None):
    path = layout_path(repository, image_path)
    entries = {}
    if only_id is not None and path.exists():
        entries = json.loads(path.read_text(encoding="utf8"))
    saved = set()
    for wp in workpieces:
        if only_id is not None and wp.instance_id != only_id:
            continue
        for key in layer_keys(wp.instance_id):
            entries.pop(key, None)
            if key not in assignments:
                continue
            if key not in placements:
                raise ValueError(f"{key} chưa có vị trí thiết kế.")
            design_id = assignments[key]
            if design_id not in saved:
                repository.save(design_id)
                saved.add(design_id)
            entry = dict(design_id=design_id, class_name=wp.class_name, pose=asdict(placements[key]))
            if key in text_instances:
                meta = text_instances[key].metadata
                entry["text"] = {k: meta[k] for k in (
                    "text", "font_path", "font_size_mm", "letter_spacing_mm", "line_spacing",
                    "bold", "italic", "underline", "case", "alignment", "wrap_width_mm") if k in meta}
            entries[key] = entry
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
        for key in layer_keys(wp.instance_id):
            entry = entries.get(key)
            if not entry or entry["class_name"] != wp.class_name:
                continue
            design_id = entry["design_id"]
            if design_id in repository.designs:
                text = text_to_design(**entry["text"]) if "text" in entry else None
                result[key] = design_id, LocalPlacement(**entry["pose"]), text
    return result
