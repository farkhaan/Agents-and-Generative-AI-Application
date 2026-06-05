def normalize_mof_type(mof_type: str | None) -> str | None:
    """
    ba, BA, Ba              → "BA"
    bph, BPh, BPH, bPh      → "BPh"
    """
    if mof_type is None:
        return None
    cleaned = mof_type.strip().upper()
    if cleaned == "BA":
        return "BA"
    if cleaned == "BPH":
        return "BPh"
    raise ValueError(
        f"Don't recognize mof_type: '{mof_type}'. Use 'BA' or 'BPh'."
    )