# Real microscopy image probe

This small secondary experiment uses one public human-mitosis micrograph to check whether the main overlap/feature observations also appear on real microscopy texture. It is an image-derived simulation, not a run on independently acquired distorted tiles.

## Source, license, and checksum

- Source: scikit-image's `human_mitosis` example image, distributed as `mitosis.tif`, 512 × 512 pixels, 8-bit grayscale.
- Pinned retrieval URL: [scikit-image data repository, commit `2cdc5ce`](https://gitlab.com/scikit-image/data/-/raw/2cdc5ce89b334d28f06a58c9f0ca21aa6992a5ba/AS_09125_050116030001_D03f00d0.tif).
- Local SHA256: `2751ba667c4067c5d30817cff004aa06f6f6287f1cdbb5b8c9c6a500308cb456`. The downloaded file matches the checksum in the [scikit-image v0.26.0 data registry](https://github.com/scikit-image/scikit-image/blob/v0.26.0/src/skimage/data/_registry.py).
- License: **CC0**. The [scikit-image documentation](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.human_mitosis) identifies the image as CC0 and credits copyright to David Root. The [CellProfiler ExampleHuman README update](https://github.com/CellProfiler/examples/commit/ab40cbdb6068b04a7e02a0a3e08042b37433a97c) also states that these example images are CC0 and says they were provided by Jason Moffat. I preserve both provider and rights-holder credits as recorded by those sources.
- Associated publication: Moffat et al., “A lentiviral RNAi library for human and mouse genes applied to an arrayed viral high-content screen,” *Cell* (2006), [doi:10.1016/j.cell.2006.01.040](https://doi.org/10.1016/j.cell.2006.01.040).

The image is kept in [`data/mitosis.tif`](data/mitosis.tif). It is a small sample (about 0.3 MB), not MERFISH data.

## Reproduce

Run from this directory with the supplied environment:

```powershell
& 'E:\k-dense-byok\projects\default\sandbox\.venv\Scripts\python.exe' .\run_real_image_probe.py
& 'E:\k-dense-byok\projects\default\sandbox\.venv\Scripts\python.exe' -m unittest -v test_probe
```

The script validates the image SHA256 and expected dimensions before analysis. It writes the per-case rows, condition summaries, metadata, and plot under [`results/`](results/). The recorded environment was Python 3.14.6, NumPy 2.5.5, SciPy 1.18.1, pandas 3.1.2, matplotlib 3.11.2, and Pillow 13.0.0.

See [`RESULTS.md`](RESULTS.md) for the short protocol, descriptive results, and limitations. The working procedure was guided by K-Dense's scientific-critical-thinking, experimental-design, and exploratory-data-analysis skills; the independent unit is the source image, so the crop pairs are treated as repeated regions rather than independent specimens (Kassis et al., 2026, [arXiv:2609.00065](https://doi.org/10.48550/arXiv.2609.00065)).
