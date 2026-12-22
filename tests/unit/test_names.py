"""gigsteady.resolve.names: the angle of a multicam item, with and without a Render in Place rename."""
from gigsteady.resolve.names import angle_of, is_rip, shows_angle, strip_rip, tag


def test_rip_suffix_forms():
    assert strip_rip("Angle A Render 18.mov") == "Angle A"
    assert strip_rip("Angle A Render 18") == "Angle A"
    assert strip_rip("Angle A  Render  7.mxf") == "Angle A"
    assert strip_rip("Render 18 Angle") == "Render 18 Angle"
    assert is_rip("Clip - Angle A Render 2.mov") and not is_rip("Clip - Angle A")


def test_shows_angle_accepts_the_renamed_item():
    assert shows_angle("Clip - Angle A Render 18.mov", "Angle A")
    assert shows_angle("Clip - Angle A", "Angle A")
    assert not shows_angle("Clip - Angle B Render 18.mov", "Angle A")
    assert not shows_angle("Clip - Angle A", "")


def test_angle_and_tag():
    assert angle_of("Clip - Static Desk Render 86.mov") == "Static Desk" and tag("Static Desk") == "SD"
    assert tag("Cam A") == "CamA" and tag("GoPro") == "GoPro"
    assert tag("Stage Right") == "SR"
