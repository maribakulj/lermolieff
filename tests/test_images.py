import io

import pytest
from PIL import Image

from lermolieff.encoders import GREY, open_image, square, to_rgb


def test_transparent_areas_become_grey():
    im = Image.new("RGBA", (10, 10), (255, 0, 0, 0))
    assert to_rgb(im).getpixel((5, 5)) == GREY
    assert square(Image.new("RGBA", (10, 20), (0, 0, 255, 255))).getpixel((224, 224)) == (0, 0, 255)


def test_transparency_key_becomes_grey():
    buf = io.BytesIO()
    Image.new("L", (4, 4), 0).save(buf, "PNG", transparency=0)
    buf.seek(0)
    assert to_rgb(Image.open(buf)).getpixel((1, 1)) == GREY


def test_16_bit_grey_is_scaled():
    im = Image.new("I;16", (4, 4), 32768)
    assert 120 <= to_rgb(im).getpixel((1, 1))[0] <= 135


def test_long_frieze_gets_a_small_canvas():
    out = square(Image.new("RGB", (40000, 400), (200, 0, 0)))
    assert out.size == (448, 448) and out.getpixel((224, 224)) != GREY and out.getpixel((224, 10)) == GREY


def test_exif_orientation_applied():
    im = Image.new("RGB", (40, 20), (0, 0, 0))
    exif = im.getexif()
    exif[0x0112] = 6  # rotated 90°: stored landscape, shown portrait
    buf = io.BytesIO()
    im.save(buf, "JPEG", exif=exif)
    buf.seek(0)
    assert open_image(buf).size == (20, 40)


def test_large_jpeg_opens_reduced(monkeypatch):
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # stands for Pillow's 89-megapixel limit
    buf = io.BytesIO()
    Image.new("RGB", (8000, 4000), (10, 20, 30)).save(buf, "JPEG")
    buf.seek(0)
    im = open_image(buf)
    assert im.size == (4000, 2000) and Image.MAX_IMAGE_PIXELS == 1000


def test_too_large_refused():
    buf = io.BytesIO()
    Image.new("RGB", (100, 100)).save(buf, "PNG")
    buf.seek(0)
    with pytest.raises(ValueError):
        open_image(buf, max_pixels=5000)


def _png(im, **kw):
    buf = io.BytesIO()
    im.save(buf, "PNG", **kw)
    buf.seek(0)
    return buf


@pytest.mark.parametrize("mode", ["1", "P", "I;16"])
def test_large_non_rgb_images_are_reduced(monkeypatch, mode):
    # Image.reduce refuses these modes; the limit is lowered so that a small image takes the large-image path
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    im = open_image(_png(Image.new(mode, (4000, 3600))))
    assert im.size == (2000, 1800) and square(im).size == (448, 448)


def test_malformed_exif_is_ignored_with_a_warning():
    buf = _png(Image.new("RGB", (40, 20)), exif=b"this is not a TIFF header")  # a garbage eXIf chunk
    with pytest.warns(UserWarning, match="EXIF orientation ignored"):
        assert open_image(buf).size == (40, 20)


def test_16_bit_grey_with_transparency_key():
    im = Image.new("I;16", (4, 4), 40000)
    im.putpixel((0, 0), 1234)
    out = to_rgb(Image.open(_png(im, transparency=1234)))
    assert out.getpixel((0, 0)) == GREY and 150 <= out.getpixel((2, 2))[0] <= 160


def test_float_image_in_unit_range():
    assert 175 <= to_rgb(Image.new("F", (4, 4), 0.7)).getpixel((1, 1))[0] <= 180
