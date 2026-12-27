# Tested environment

**0.2.0.** The end-to-end run below was done with 0.1.0 and not repeated: 0.2.0 leaves the encoders, the heads and the
image preparation of these images unchanged. The 448 px images given to the encoders by 0.1.0 and 0.2.0 are byte-identical on
all 87,004 ICAI images (the 788 test images and the 11 training shards), checked again after the last image fixes. Only the removal of implied codes changed: it alters the codes
of 9 (c-radio) and 6 (pe-spatial) of the 788 test images, none among the first 32 (indices 169 to 729).

End-to-end check (image → codes) of version 0.1.0, installed with `pip install ".[c-radio,pe-spatial,train]"` in a fresh Kaggle
environment (Python 3.13.15, NVIDIA Tesla T4), 25/10/2026: for the first 32 test images of
`davanstrien/iconclass-vlm-brillfull` (revision `8045366`), both variants return exactly the published codes (32/32 each).

| package | version |
|---|---|
| torch | 2.11.0+cu128 |
| torchvision | 0.26.0+cu128 |
| transformers | 5.16.1 |
| timm | 1.0.29 |
| open_clip_torch | 3.3.0 |
| einops | 0.8.2 |
| numpy | 2.1.3 |
| pillow | 13.0.0 |
| huggingface_hub | 1.29.0 |
| pyarrow | 23.0.1 |
| safetensors | 0.8.0 |
