"""Whether a shot got its gyro, and why not, from an output's report (the text gyro.fuse leaves in ``gyro``)."""
from __future__ import annotations

USED = ("used", "gyro-only")       # the two outcomes of gyro.fuse in which the gyro shaped the path


def gyro_fields(rep: dict) -> dict:
    """{"gyro": did the gyro shape the path, "gyro_status": the report's own words, with what explains a rejection}.
    A report with no ``gyro`` never tried it: lock mode, gyro off, or a camera that records none."""
    g = rep.get("gyro")
    if not g:
        return {"gyro": False, "gyro_status": "not tried (lock mode, gyro off, or no gyro in the file)"}
    why = []
    if g not in USED:
        if str(rep.get("gyro_cal") or "").startswith("mismatch"):
            why.append(rep["gyro_cal"])
        if rep.get("r2") is not None:
            why.append(f"own fit R2 {rep['r2']:.2f}")
    return {"gyro": g in USED, "gyro_status": f"{g} ({'; '.join(why)})" if why else g}
