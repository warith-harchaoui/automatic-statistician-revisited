# Recent benchmark results

13 public monthly series, trained on 2006 to 2025 and forecast over
the months of 2026 published when the data were built
(`make_data.py`, `provenance.json`).

The tails postdate the release of Chronos-Bolt, Chronos-2 and
TimesFM 2.5, which cannot have seen them. Timestral 1.0 (weights
published on 14 October 2026) and NVIDIA Kumo Tabular (September 2026)
came out while the tails were being published, EpICL (December 2026,
built on Kumo Tabular) after them. Nothing here rules out that their
training saw part of them, so their rows remain an upper bound.

Most of the series are US monthly series from FRED, the St. Louis Fed's
database. A shock of 2026 reaches several of them at once, so they are
fewer independent tests than their number suggests.

Standardised RMSE: each series' RMSE divided by the best RMSE on that
series among the methods listed, so 1.00 is the best; median over the 13
series, lower is better. 95 % interval, P(best) and tied: a bootstrap over
the series (2000 resamples, seed 0), read as in `benchmark/RESULTS.md`.
MASE: mean absolute error over the training part's mean absolute
one-step change, median across series.

| method | family | median | 95 % interval | P(best) | tied | mean | series won | 90 % coverage | MASE |
|---|---|---|---|---|---|---|---|---|---|
| chronos2 | foundation | 1.42 | 1.33 to 1.63 | 0.13 | yes | 1.72 | 0 | 0.79 | 0.66 |
| chronos_bolt_base | foundation | 1.43 | 1.23 to 1.89 | 0.11 | yes | 1.67 | 0 | 0.80 | 0.64 |
| nhits | deep learning | 1.48 | 1.15 to 2.32 | 0.11 | yes | 1.81 | 0 |  | 1.13 |
| timesfm_2p5 | foundation | 1.48 | 1.31 to 1.81 | 0.01 | yes | 1.80 | 1 | 0.78 (80 % band) | 0.90 |
| nbeats | deep learning | 1.55 | 1.32 to 2.09 | 0.01 | yes | 1.88 | 1 |  | 1.02 |
| kumo_lags | foundation | 1.56 | 1.13 to 1.85 | 0.07 | yes | 1.83 | 1 |  | 0.71 |
| auto_ets | classical | 1.58 | 1.43 to 1.82 | 0.00 | yes | 1.97 | 0 | 0.81 | 1.04 |
| timestral_209m | foundation | 1.58 | 1.17 to 1.73 | 0.17 | yes | 1.71 | 1 | 0.83 | 0.62 |
| abcd_2014_port_mixture | structure search | 1.58 | 1.49 to 2.46 | 0.01 | yes | 3.84 | 0 | 0.77 | 1.35 |
| abcd_2014_port | structure search | 1.58 | 1.49 to 2.43 | 0.01 | yes | 3.80 | 0 | 0.77 | 1.28 |
| epicl_lags | foundation | 1.63 | 1.39 to 3.20 | 0.00 | yes | 2.61 | 0 | 0.76 | 1.55 |
| seasonal_naive | classical | 1.64 | 1.16 to 2.33 | 0.18 | yes | 2.13 | 2 | 0.91 | 1.17 |
| auto_theta | classical | 1.64 | 1.14 to 1.84 | 0.12 | yes | 1.91 | 2 | 0.84 | 0.99 |
| lightgbm_lags | machine learning | 1.65 | 1.42 to 2.23 | 0.03 | yes | 2.01 | 2 |  | 0.78 |
| auto_arima | classical | 1.69 | 1.36 to 1.95 | 0.02 | yes | 1.96 | 1 | 0.78 | 0.92 |
| pysr | symbolic regression | 2.21 | 1.63 to 3.64 | 0.01 |  | 3.84 | 2 |  | 1.33 |
| naive | classical | 3.98 | 2.34 to 4.91 | 0.00 |  | 4.26 | 0 | 0.82 | 2.20 |
| gplearn | symbolic regression | 4.23 | 2.69 to 6.25 | 0.00 |  | 29.75 | 0 |  | 2.05 |

## A second reading

The standardised RMSE above divides by the best method on each
series, so adding or removing a method changes every score. Here each
RMSE is divided by that of the seasonal naive forecast instead.
Relative is the geometric mean of these ratios over the series: below
1 beats seasonal naive.

The leader on this reading, timestral_209m, is compared with every other
method by a paired Wilcoxon test on the log ratios. Holm's correction
holds the chance of any false separation to 5 % over all the
comparisons. 2 of the 17 other methods are separated from the leader.

Median coverage is each method's coverage per series, then its median
over the series, which the long series cannot dominate as they do the
pooled coverage of the table above.

| method | family | relative | mean rank | Holm p against the leader | separated | median coverage |
|---|---|---|---|---|---|---|
| timestral_209m | foundation | 0.84 | 6.8 |  |  | 0.90 |
| chronos_bolt_base | foundation | 0.85 | 6.3 | 1.000 |  | 0.90 |
| chronos2 | foundation | 0.86 | 7.4 | 1.000 |  | 0.90 |
| kumo_lags | foundation | 0.88 | 7.1 | 1.000 |  |  |
| timesfm_2p5 | foundation | 0.89 | 7.3 | 1.000 |  | 0.90 (80 % band) |
| nhits | deep learning | 0.90 | 7.3 | 1.000 |  |  |
| auto_theta | classical | 0.92 | 8.5 | 1.000 |  | 0.90 |
| nbeats | deep learning | 0.94 | 8.2 | 1.000 |  |  |
| auto_arima | classical | 0.97 | 8.5 | 1.000 |  | 0.89 |
| auto_ets | classical | 0.97 | 10.2 | 0.399 |  | 0.90 |
| lightgbm_lags | machine learning | 0.98 | 9.8 | 1.000 |  |  |
| seasonal_naive | classical | 1.00 | 9.2 | 1.000 |  | 1.00 |
| epicl_lags | foundation | 1.14 | 10.3 | 0.817 |  | 0.89 |
| abcd_2014_port | structure search | 1.28 | 10.5 | 0.622 |  | 0.80 |
| abcd_2014_port_mixture | structure search | 1.30 | 10.9 | 0.557 |  | 0.80 |
| pysr | symbolic regression | 1.38 | 11.0 | 1.000 |  |  |
| naive | classical | 2.03 | 15.5 | 0.012 | yes | 1.00 |
| gplearn | symbolic regression | 3.08 | 16.4 | 0.027 | yes |  |

## Whole tails

A 90 % band aims to contain each held-out step nine times in ten, which
says little about a whole tail. The first count is the number of series
whose every step is inside the band. A simultaneous band aims at 90 % of
whole tails: the same band widened by one factor per series, read off
joint draws of the forecast before the tail is seen. Only a method whose
run recorded such draws has one.

The width of a band is its mean over the tail divided by the mean
absolute one-step change of the training part, the unit of MASE, then
the median over the series. Of two bands that hold as many tails, the
narrower one says more.

| method | whole tails inside the band | width | inside the simultaneous band | width |
|---|---|---|---|---|
| seasonal_naive | 9 of 13 | 7.5 |  |  |
| naive | 7 of 13 | 9.8 |  |  |
| auto_theta | 6 of 13 | 5.9 |  |  |
| auto_arima | 5 of 13 | 6.3 |  |  |
| auto_ets | 5 of 13 | 5.8 |  |  |
| chronos2 | 5 of 13 | 2.8 |  |  |
| timestral_209m | 5 of 13 | 3.1 |  |  |
| timesfm_2p5 (80 % band) | 4 of 13 | 4.2 |  |  |
| abcd_2014_port | 3 of 13 | 4.3 | 8 of 13 | 6.0 |
| abcd_2014_port_mixture | 3 of 13 | 4.3 |  |  |
| chronos_bolt_base | 3 of 13 | 3.4 |  |  |
| epicl_lags | 3 of 13 | 5.3 | 10 of 13 | 9.1 |

