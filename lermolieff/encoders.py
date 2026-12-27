"""The two frozen image encoders, pinned to a revision, and their feature functions (image list -> L2-normalised float16 vectors)."""

from __future__ import annotations

import warnings

import numpy as np
import torch
from PIL import Image, ImageOps

ENCODERS = {
    "c-radio": ("nvidia/C-RADIOv3-L", "9d0413465e8a91e67bbf2c1ad342815478d1b906",
                "|square-grey128|448|bicubic|autocast-fp16|summary+meanspatial|l2-each-then-l2"),
    "pe-spatial": ("timm/vit_pe_spatial_large_patch14_448.fb", "ac6f424680a305470340dac75a0a9b4c47ee030f",
                   "|square-grey128|448|bicubic|autocast-fp16|meanpatch|l2"),
}


def feature_config(name: str) -> str:
    return "{}@{}{}".format(*ENCODERS[name])


GREY = (128, 128, 128)
MAX_PIXELS = 1_000_000_000  # refuse larger images: decoded, Pillow keeps RGB on 4 bytes a pixel (4 GB at this size, and the
# peak is about twice that when no reduction applies, while the image is turned upright and converted)
WORK_SIDE = 1792  # four times the encoders' input: larger images are brought down to it before padding


def open_image(path, max_pixels: int = MAX_PIXELS) -> Image.Image:
    """Open an image of any size up to max_pixels, decoded and turned upright.

    Pillow refuses images above about 179 megapixels (its guard against decompression bombs); large museum scans pass that limit.
    Up to max_pixels the image is opened; above Pillow's limit (89 megapixels), a JPEG is decoded at a reduced scale and any other
    format is reduced right after decoding, to at least 1,792 px on its short side. Smaller images are decoded in full, as in
    training. Not thread-safe: Pillow's limit is global and is lifted while the image is read.
    """
    limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None  # the check below replaces it
    try:
        im = Image.open(path)  # reads the header only
        if im.width * im.height > max_pixels:
            raise ValueError(f"{path}: {im.width} x {im.height} pixels, above max_pixels={max_pixels:,}")
        big = bool(limit) and im.width * im.height > limit
        turned = False
        if big and im.format == "JPEG":
            k = WORK_SIDE / min(im.size)
            im.draft(None, (round(im.width * k), round(im.height * k)))
        im.load()
        if big and min(im.size) >= 2 * WORK_SIDE:
            im = upright(im)  # before any conversion: a conversion through numpy drops the EXIF orientation
            turned = True
            if im.mode not in _REDUCIBLE:  # Image.reduce refuses 1, P and 16-bit modes
                im = to_rgb(im)
            im = im.reduce(min(im.size) // WORK_SIDE)
    finally:
        Image.MAX_IMAGE_PIXELS = limit
    return im if turned else upright(im)


_REDUCIBLE = {"L", "LA", "RGB", "RGBA", "RGBa", "RGBX", "CMYK", "I", "F"}


def upright(im: Image.Image) -> Image.Image:
    """The image turned by its EXIF orientation; unchanged, with a warning, if its EXIF cannot be read (0.1 ignored EXIF)."""
    try:
        return ImageOps.exif_transpose(im)
    except Exception as e:  # malformed EXIF: TypeError, struct.error, SyntaxError ("not a TIFF file") and others
        warnings.warn(f"EXIF orientation ignored ({type(e).__name__}: {e})", stacklevel=2)
        return im


def to_rgb(im: Image.Image) -> Image.Image:
    """RGB, with transparent areas (alpha band or transparency key) laid on the same mid grey as the padding, not on black;
    16-bit and float greyscale scaled to 8 bits instead of clipped to white."""
    if im.mode.startswith("I;16") or im.mode in ("I", "F"):  # before the transparency branch: RGBA would clip 16 bits to white
        a = np.asarray(im, dtype=np.float32)
        hi = float(a.max()) if a.size else 0.0
        if im.mode.startswith("I;16"):
            top = 65535.0
        elif im.mode == "F" and hi <= 1.0:
            top = 1.0  # float images stored in 0..1
        else:
            top = 255.0 if hi <= 255 else 65535.0 if hi <= 65535 else hi
        g = np.clip(a * (255.0 / top), 0, 255).astype(np.uint8)
        key = im.info.get("transparency")
        if isinstance(key, (int, float)):
            g[a == key] = GREY[0]
        return Image.fromarray(g, "L").convert("RGB")
    if im.has_transparency_data:
        im = im.convert("RGBA")
        return Image.alpha_composite(Image.new("RGBA", im.size, GREY + (255,)), im).convert("RGB")
    if im.mode == "RGB":
        return im
    return im.convert("RGB")


def square(im: Image.Image) -> Image.Image:
    """Upright (EXIF orientation), RGB on grey, padded to a square on mid grey, then 448 px bicubic.

    An image longer than 1,792 px is first brought down to 1,792 px on its long side (bicubic), so that the square canvas stays
    small (a 40,000 x 4,000 frieze would otherwise need a 1.6-gigapixel canvas); no ICAI image is that large.
    """
    im = to_rgb(upright(im))
    if max(im.size) > WORK_SIDE:
        k = WORK_SIDE / max(im.size)
        im = im.resize((max(1, round(im.width * k)), max(1, round(im.height * k))), Image.BICUBIC)
    s = max(im.size)
    c = Image.new("RGB", (s, s), GREY)
    c.paste(im, ((s - im.width) // 2, (s - im.height) // 2))
    return c.resize((448, 448), Image.BICUBIC)


def load_encoder(name: str, device="cpu"):
    """The feature function of an encoder; device is any torch device ("cuda", "cuda:1", torch.device(...)), fp16 on CUDA."""
    repo, rev, _ = ENCODERS[name]
    device = torch.device(device)
    cuda = device.type == "cuda"  # 0.1 tested device == "cuda": "cuda:1" or a torch.device silently ran in fp32
    if name == "c-radio":
        from transformers import AutoModel, CLIPImageProcessor

        model = AutoModel.from_pretrained(repo, revision=rev, trust_remote_code=True).to(device).eval()
        processor = CLIPImageProcessor.from_pretrained(repo, revision=rev)

        @torch.no_grad()
        def features(images):
            px = processor(images=[square(i) for i in images], return_tensors="pt", do_resize=False).pixel_values.to(device)
            with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):  # RADIO normalises its input itself
                summary, spatial = model(px)
            v = torch.cat([torch.nn.functional.normalize(summary.float(), dim=-1),
                           torch.nn.functional.normalize(spatial.float().mean(1), dim=-1)], 1)
            return torch.nn.functional.normalize(v, dim=-1).cpu().numpy().astype(np.float16)

        return features

    import timm
    import torchvision.transforms as T
    from huggingface_hub import hf_hub_download

    weights = hf_hub_download(repo, "model.safetensors", revision=rev)
    model = timm.create_model("vit_pe_spatial_large_patch14_448", pretrained=True,
                              pretrained_cfg_overlay={"file": weights}).to(device).eval()
    to_t = T.Compose([T.ToTensor(), T.Normalize([0.5] * 3, [0.5] * 3)])  # the model's own mean and std

    @torch.no_grad()
    def features(images):
        x = torch.stack([to_t(square(i)) for i in images]).to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
            tokens = model.forward_features(x)
        v = tokens[:, getattr(model, "num_prefix_tokens", 0):].float().mean(1)  # mean of the patch tokens (timm's own pooling)
        return torch.nn.functional.normalize(v, dim=-1).cpu().numpy().astype(np.float16)

    return features
