# Does a structure chosen by its past forecasts beat the BIC winner?

BIC picks the structure that best explains the training part. A structure
that explains the past well does not always continue it well:
[optimiser](../optimiser/README.md) found that BIC does not rank
extrapolations. [run.py](run.py) tries the direct alternative and chooses
the structure that forecast the training part best. On each of the thirteen
series it takes the ten best structures of the depth-5 search and refits
them on all the training data, as [refit](../refit/README.md) does.

Each structure then forecasts the end of the training part from three inner
origins, one horizon apart. At each origin it is refitted on the earlier
data alone. The inner error of a structure is the RMSE of these forecasts
divided by the mean absolute one-step change of the series, averaged over
the origins. The structure with the lowest inner error is chosen.

The same forecasts recalibrate the 90 % band. The miss at each inner step is
divided by the standard deviation the model announced for that step. The 5 %
and 95 % quantiles of these ratios replace the Gaussian -1.645 and 1.645.
The interval score adds the width of a band to a penalty for each value it
misses, so lower is better. [results.json](results.json) holds every score.

| series | BIC given up | inner error, BIC winner to chosen | RMSE, chosen / BIC | coverage of the BIC winner's band, Gaussian to recalibrated | interval score, recalibrated / Gaussian |
|---|---|---|---|---|---|
| airline | 0.5 | 0.60 to 0.58 | 1.118 | 0.80 to 0.93 | 0.96 |
| solar | 183.2 | 3.27 to 3.13 | 0.834 | 0.66 to 0.76 | 0.53 |
| mauna | 82.1 | 1.38 to 1.00 | 1.985 | 0.75 to 1.00 | 0.95 |
| wheat | 0.0 | 3.15 to 3.15 | 1.000 | 0.89 to 0.89 | 1.01 |
| temperature | 25.8 | 1.09 to 1.09 | 1.001 | 0.91 to 0.86 | 1.01 |
| internet | 58.0 | 2.44 to 1.90 | 0.998 | 0.91 to 1.00 | 2.67 |
| call centre | 12.7 | 10.63 to 9.60 | 1.860 | 1.00 to 1.00 | 3.86 |
| radio | 5.4 | 1.39 to 1.39 | 1.000 | 1.00 to 0.75 | 1.11 |
| gas | 10.7 | 3.53 to 3.46 | 1.006 | 0.81 to 0.98 | 1.32 |
| sulphuric | 46.2 | 1.99 to 1.80 | 0.985 | 0.40 to 0.17 | 1.71 |
| unemployment | 5.9 | 1.53 to 1.48 | 1.000 | 0.93 to 0.98 | 0.94 |
| births | 45.1 | 0.71 to 0.63 | 0.649 | 0.76 to 0.86 | 0.77 |
| wages | 55.4 | 8.72 to 4.31 | 1.185 | 0.04 to 0.69 | 0.41 |

- **Past forecasts choose another structure almost everywhere.** The choice
  changes on 12 series of 13, for a BIC up to 183 points worse (solar).
- **The new choice does not forecast better.** Its error is lower by more than
  1 % on 3 series, higher on 4, nearly double on mauna and call centre. On
  average it is 8 % higher (geometric mean). Thirteen series do not separate
  the two scores (paired Wilcoxon test, p = 0.57).
- **The recalibrated band covers more without scoring better.** The median
  coverage of the BIC winner's band rises from 0.81 to 0.89. Its interval
  score improves on 6 series, worsens on 7 and ends 11 % worse on average,
  because the band becomes far too wide on internet and call centre.

The search therefore keeps BIC and the Gaussian band.

The inner errors are optimistic. The search had read the whole training part
before proposing these structures. Each inner refit also starts from
parameters fitted on all of it. The held-out tail is read only for the final
scores. The quantiles of the band rest on three stretches of successive
errors. Neighbouring errors look alike, so a stretch holds far fewer
independent measurements than points.
