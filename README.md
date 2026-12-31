# Daedalus: proton storm forecasts from Surya, NASA's heliophysics foundation model

Can a foundation model that has only ever learned to predict the next image of the Sun tell us when a solar proton
storm is coming?

[Surya](https://github.com/NASA-IMPACT/Surya) is a 366M-parameter spatiotemporal transformer that NASA and IBM
pretrained on full-disk images from the Solar Dynamics Observatory (8 AIA EUV channels and 5 HMI magnetic and velocity
products, 4096 x 4096 pixels). Its paper fine-tunes it for flares, solar wind, active-region maps and EUV spectra, but
not for solar energetic particles. This project asks that question, and compares the answer with
[Icarus](https://github.com/PriyankaCreates/icarus), a forecaster that sees only GOES proton fluxes.

## The forecast

At 00:00 UT each day: will a storm (protons above 10 MeV crossing 10 pfu at geostationary orbit) start in the next
24 hours? Storms come from NASA CCMC's CLEAR SEP benchmark list. Days that fall inside a running storm are not scored.

| | Years | Forecast days | Days with a storm starting |
|---|---|---|---|
| Train | 13 May 2010 to 2019 | 948 (every storm day and the 2 days before it, plus every 4th other day) | 41 |
| Test | 2020 to 2024 | 1,787 (every day) | 32 |

The test years come after Surya's 2011-2019 pretraining data, and every choice (feature set, PCA size, regularisation,
warning threshold) is made by leave-one-year-out cross-validation inside the training years.

## Method

1. For each forecast day, the two SDO frames Surya expects (t - 60 min and t) are streamed from the public
   `nasa-surya-bench` bucket and passed once through the frozen encoder.
2. The 65,536 output tokens are pooled into three 1280-number summaries: the disk average, the per-feature maximum,
   and the average of the 64 tokens with the largest norm (in practice, the active regions). A 4 x 4 pooled map is also
   kept.
3. A logistic regression on a PCA of those features gives the storm probability.
4. A second model combines that probability with Icarus's, to see whether the images add anything Icarus lacks.

Icarus's probabilities come from its strict past-to-future model (trained on 1986-2011), so they are out of sample
for every year here. Its warning threshold is chosen on 2012-2019 by the same rule as Surya's (highest Heidke skill
score).

The frozen encoder is a deliberate first step: each forecast day costs about 1.1 GB of images, so a full LoRA
fine-tune that reads the images every epoch is out of reach on free GPUs.

## Results

Pending the GPU run. One baseline number is already in: issued once a day at 00:00 UT, Icarus warns 7 of the 32
storm days in 2020-2024 with 3.6 false alarms a year (ROC AUC 0.62). Icarus is built to be issued every hour, and many
storms start within an hour or two of their flare, so a single morning look at the proton flux misses them. That gap is what
the images could fill.

## Running it

The feature extraction needs a GPU and about 3 TB of downloads, split into 6 shards that each fit in one Kaggle
session:

1. Open `notebooks/kaggle_extract.ipynb` on Kaggle (GPU T4 x1, Internet on).
2. Run it once with `LIMIT = 3` to time it, then commit one run per `SHARD` (0 to 5).
3. Download `surya_features_shard<k>.npz` from each run's output and run

```
python scripts/merge_and_score.py surya_features_shard*.npz
```

Everything else runs on a laptop:

```
pip install -r requirements.txt
python scripts/make_plan.py           # forecast days -> data/plan.csv
python scripts/score.py --synthetic   # pipeline check with fake features
pytest                                # includes a tiny random-weight Surya run
```

`tests/` needs a checkout of NASA-IMPACT/Surya (set `SURYA_DIR`).

## Data

- CLEAR SEP benchmark event list, NASA CCMC (`data/clear_sep_events.csv`).
- SDO frames and Surya-1.0 weights, NASA-IBM, from `nasa-surya-bench` and Hugging Face `nasa-ibm-ai4science/Surya-1.0`.
- Icarus daily probabilities at 00:00 UT (`data/icarus_daily_00ut.csv`).

## Author

Priyanka Banik, Birla Institute of Technology and Science, Pilani
