# Changelog

## 0.2.0 (not released yet)

**Hierarchy read from the official tree.** `hierarchy.ancestors` now reads the base tree of
[iconclass/data](https://github.com/iconclass/data) (commit `0595358`, CC0 1.0), shipped as `lermolieff/iconclass_tree.json.gz`
(247 kB, 40,720 notations, built by `tools/build_iconclass_tree.py`). The reading of the notation used in 0.1 is kept as
`hierarchy.notation_ancestors`. It went wrong in two ways, measured on the 2,604 Iconclass codes of an independent benchmark
(94 % read alike):
- doubled letters: `11HH` (female saints) is a child of `11H` (saints), which 0.1 missed (143 codes); `11QQ712` is a variant of
  `11Q712`, and 0.1 invented the non-codes `11QQ` and `11QQ7` (46 codes);
- keys: `25G3(+351)` has the ancestors `25G3(+35)` and `25G3(+3)`, which 0.1 did not give.

The new reading gives the same ancestors and validity as the official expansion on all its 1,346,423 notations
(`ICONCLASS_DATA=<checkout> pytest tests/test_hierarchy.py`). A code outside the tree is not `valid`; it keeps the ancestors of its
longest prefix that the tree holds. Compounds are split on the colons outside brackets everywhere, spaces around them trimmed
(`hierarchy.normalise`). Caches are bounded (`functools.lru_cache`).

**Effect on the published figures (ICAI, 788 test images): at most 0.1 point.** c-radio 54.8 % (0.1: 54.8), pe-spatial 46.6 %
(46.7), Qwen3.5-9B 48.3 % (48.3), 4B 44.8 % (44.8). `rescore` gives both measures. `most_specific` also drops a code that is an
ancestor in the tree of another predicted code (`11H` beside `11HH(MARY MAGDALENE)`): the heads' published codes are re-filtered
by this rule before scoring, exact F1 0.2746 (0.2748) for c-radio.

**Images.** `encoders.open_image` opens scans above Pillow's 179-megapixel guard, up to 1 gigapixel (a JPEG above 89 megapixels is
decoded at a reduced scale, at least 1,792 px on its short side); `square` turns images upright by their EXIF orientation and lays
transparent areas on the mid grey of the padding instead of black. None of the 87,004 ICAI images (train and test) has an EXIF
orientation, transparency or more than 250,000 pixels: training and the published figures are unchanged.

**Device.** fp16 autocast was enabled only when the device was the string `"cuda"`; `"cuda:1"` or a `torch.device` ran in fp32
without warning. It now follows the device type.

**Not changed.** The heads are the same files as in 0.1 (vocabularies built with the reading of 0.1); `head.build_vocab` and
`head.targets` now use the tree, so a head retrained with 0.2 is not the published one. The padding is still part of the mean of
the spatial tokens (see the README, Limits).
