"""Browser rendering preserves original files and caches transcoded images."""
import pytest
from PIL import Image


@pytest.mark.parametrize("ext,mode", [("tif", "RGB"), ("tiff", "CMYK"), ("tif", "PA"), ("tif", "I;16"), ("bmp", "RGB"), ("png", "RGB")])
def test_upright_surface(b, tmp_path, ext, mode):
    path = tmp_path / f"test.{ext}"
    Image.new(mode, (37, 14)).save(path)
    original = path.read_bytes()
    b.add_files("docs", [path])
    ref = b["docs"].rows()[0]["unit_ref"]
    rendered = b.render_surface(ref)
    with Image.open(rendered) as img:
        assert img.format == "PNG" and img.size == (37, 14)
    assert rendered == b.render_surface(ref)
    assert ("cache" in rendered.parts) == (ext != "png")
    assert path.read_bytes() == original


@pytest.mark.parametrize("mode", ["I", "F"])
def test_high_depth_tiff_preserves_contrast(b, tmp_path, mode):
    path = tmp_path / "scan.tif"
    scan = Image.new(mode, (2, 1))
    scan.putdata([1000, 2000])
    scan.save(path)
    b.add_files("docs", [path])
    with Image.open(b.render_surface(b["docs"].rows()[0]["unit_ref"])) as img:
        assert img.getpixel((0, 0)) < img.getpixel((1, 0))
