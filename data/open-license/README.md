# Open-license extra dataset

8 CC0 images from the **Cleveland Museum of Art Open Access** collection,
each split into 4×5, 6×8 and 8×10 puzzles. The course data is untouched;
this directory is an independent external set.

## Provenance / license

All images are CC0 1.0. Source pages and image URLs are in `sources.json`.
The generated puzzles keep the original coordinates in
`generated/ground_truth.csv` and each `generated/puzzles/<id>/manifest.json`
(row, col, x, y, width, height, seed, crop).

| object | title | creator | type | license | source |
|---|---|---|---|---|---|
| 92937 | Stag at Sharkey's | George Bellows (American, 1882–1925) | Painting | CC0 | https://clevelandart.org/art/1922.1133 |
| 136510 | Water Lilies (Agapanthus) | Claude Monet (French, 1840–1926) | Painting | CC0 | https://clevelandart.org/art/1960.81 |
| 108501 | Melencolia I | Albrecht Dürer (German, 1471–1528) | Print | CC0 | https://clevelandart.org/art/1926.211 |
| 112932 | Beatrice | Odilon Redon (French, 1840–1916); Auguste Clot (French, 1858–1936); Ambroise Vollard (French, 1867–1939) | Print | CC0 | https://clevelandart.org/art/1931.50 |
| 156283 | Bridal Veil, Yosemite | Carleton E. Watkins (American, 1829–1916) | Photograph | CC0 | https://clevelandart.org/art/1992.12 |
| 155859 | Untitled (Farm Animals) | Adolphe Braun (French, 1812–1877) | Photograph | CC0 | https://clevelandart.org/art/1991.162 |
| 110565 | Fighting Horses | Théodore Géricault (French, 1791–1824) | Drawing | CC0 | https://clevelandart.org/art/1929.13 |
| 148753 | Violette Heymann | Odilon Redon (French, 1840–1916) | Drawing | CC0 | https://clevelandart.org/art/1926.1976 |

## Reproduce

```bash
cd code
python experiments/download_open_license.py   # downloads raw/ from sources.json (raw/ is gitignored)
python experiments/build_open_license.py
python -m jigsaw.cli --data-root ../data/open-license/generated \
  run-suite --methods l1_bb,mgc_bb,mgc_pointer,mgc_portfolio,lp \
  --out ../results/extra
```

Learned external test uses the model trained on the original 23 Met images:

```bash
python -m jigsaw.cli --data-root ../data/open-license/generated \
  run-suite --methods learned --model ../results/learned_model.joblib \
  --out ../results/extra_learned
```

> Note: the learned model was trained on the original 23 Met paintings only;
> these 8 Cleveland images are unseen sources, so this is an external test.
