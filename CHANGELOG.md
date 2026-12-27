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

Checks: every notation of the official expansion (1,346,423) is `valid`, except the template `32B35(...)` and its 12 keys, which
notations.txt lacks; so is every template once its name is filled in, also when digits and a key follow the name
(`61BB2(HURREM SULTAN)1(+522)`), and keys that take a name (`43C(+4(BALL))`) are read. On all these notations the ancestors are
the same as those of a separate implementation written for that benchmark. The validity check runs with
`ICONCLASS_DATA=<checkout of iconclass/data> pytest tests/test_hierarchy.py`.

A code outside the tree is not `valid`; it keeps the ancestors of its longest prefix that the tree holds (`41AA3` those of `41A`,
the undefined key `25F23(+9999)` those of `25F23`; no shorter key is invented). Compounds are split on the colons outside brackets
everywhere, spaces around them trimmed, URL escapes decoded and an `https://iconclass.org/` or `iconclass:` prefix removed
(`hierarchy.normalise`). Two keys in a row and a blank key name are not valid. Caches are bounded (`functools.lru_cache`); the
fallback looks among the first 256 characters only and does not cache the prefixes it tries, so a code thousands of characters
long neither recurses nor fills the cache.

`most_specific` drops a code that is an ancestor in the tree of another code of the list (`11H` beside `11HH(MARY MAGDALENE)`), and
a non-code that is a prefix of another in the reading of 0.1 (`11QQ` beside `11QQ712`: the vocabularies of the published heads,
built with that reading, hold such prefixes). It returns codes normalised and drops blanks. It changes the codes of 9 (c-radio)
and 6 (pe-spatial) of the 788 test images.

**Measures.** `hier_f1` drops blank codes (a blank truth against a blank prediction scored 1); `paired_bootstrap` refuses score
vectors or groups of different lengths instead of silently drawing from the shorter; the docstring of `branch_f1` says that only
images whose truth has the branch are scored (the per-branch figures lean towards recall). Floors of the measure on ICAI,
for reference (c-radio: 54.7 %): the predictions of c-radio shuffled across the test images score 12.6 %, and one fixed list for
every image, the 20 most frequent ancestors (chosen on the test itself, so an upper value for a constant), 23.6 %.

**Head.** `asym_loss` computes in fp32 (in fp16 it underflowed to NaN); `Head.probs` takes a single vector; `build_vocab`
normalises the training codes and drops blanks (only a retrained head is affected).

**Prediction.** `predict` reports an unreadable image on stderr and as an `"error"` line, goes on with the others and exits with
status 1; a head trained on an encoder configuration this version does not know stops with a message naming both; output is
UTF-8 whatever the console.

**Effect on the published figures (ICAI, 788 test images): about 0.1 point.** Hierarchical F1, 0.2 (0.1): c-radio 54.7 % (54.8),
pe-spatial 46.6 % (46.7), Qwen3.5-9B 48.3 % (48.3), 4B 44.7 % (44.8); c-radio − 9B +6.4 [+5.0; +7.8] (+6.5 [+5.1; +7.9]). The
heads' published codes are re-filtered by the rule above before scoring; exact F1 0.2746 (0.2748) for c-radio. `rescore` gives
both measures. 13 of the 1,627 distinct test labels are not valid codes (`31000`, `71Z(Maccabees 1:8)`, `44A1(+4)(LEIDEN)`…).

**Images.**
- `encoders.open_image` opens scans above Pillow's 179-megapixel guard, up to 1 gigapixel (`max_pixels`, 4 GB once decoded).
  Above 89 megapixels a JPEG is decoded at a reduced scale, and another format is reduced right after decoding, to at least
  1,792 px on its short side.
- `square` brings an image longer than 1,792 px down to 1,792 px before padding (0.1 allocated a square canvas on the long side: a
  40,000 x 4,000 frieze needed 1.6 gigapixels). It turns images upright by their EXIF orientation, lays transparent areas (alpha
  band or transparency key, also in 16-bit greyscale) on the mid grey of the padding instead of black, and scales 16-bit and float
  greyscale (0..1 or 0..255) to 8 bits instead of
  clipping it to white. Requires Pillow 10.1.
- None of the 87,004 ICAI images (train and test) has an EXIF orientation, transparency or more than 250,000 pixels: training and
  the published figures do not depend on these changes.

**Device.** fp16 autocast was enabled only when the device was the string `"cuda"`; `"cuda:1"` or a `torch.device` ran in fp32
without warning. It now follows the device type.

**Retraining (`train.py`).** Same recipe, seeds, split, grid and tie rule (the lowest threshold) as 0.1; only the bookkeeping
changes. The journal records the mean loss of the epoch (it held the loss of the last, partial batch) and is restarted by each run;
`head.pt` and the feature manifests are written atomically; images are read 32 at a time from the shard; targets are kept as bytes;
`code_sha256` hashes the whole package (it hashed `train.py` alone); `resultats.json` lists the test images byte-identical to a
training image (3 of 788); a `--limit` too small for a validation set now stops with a message instead of crashing.
Left as they were, on purpose: no learning-rate schedule and no gradient clipping (they would change the published heads), and a
validation drawn by byte-identical groups only (near-duplicates can sit on both sides; see Limits).

**Not changed.** The heads are the same files as in 0.1 (vocabularies built with the reading of 0.1); `head.build_vocab` and
`head.targets` now use the tree, so a head retrained with 0.2 is not the published one. The padding is still part of the mean of
the spatial tokens (README, Limits). The per-branch figures (`resultats/par_usage.json`) are those of 0.1.
