def assess(component: dict, topology: dict, diagnostics: dict, roi_contact: bool,
           possible_noise_below_px: int) -> tuple[str, list[str]]:
    flags=[]
    if component["area_px"] < possible_noise_below_px: flags.append("POSSIBLE_NOISE")
    if component["touches_image_border"] or roi_contact: flags.append("PARTIAL_OBJECT")
    if not topology["valid"]: flags.append("INVALID_TOPOLOGY")
    if topology["reconstruction_iou"] < 0.98: flags.append("AMBIGUOUS_HOLE")
    if diagnostics.get("touching_suspect"): flags.append("TOUCHING_OR_MERGED_SUSPECT")
    if not topology["contours"]: flags.append("INSUFFICIENT_GEOMETRY")
    status=flags[0] if flags else "VALID_CANDIDATE"
    return status,flags
