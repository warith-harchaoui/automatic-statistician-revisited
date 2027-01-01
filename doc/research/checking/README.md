# How often do the model checks reject a right model?

A model check is calibrated when it rejects a true model 5 % of the time at
the 5 % level. [run.py](run.py) draws 40 series of 100 points from each of
two known Gaussian processes, `SE + WN` and `Per + WN`. It checks every
series with the model that generated it, at the generating parameters
(known) and after a fit to the draw (refitted), as a report does.
[results.json](results.json) holds every rate. About half an hour.

| model | MMD on the first component | MMD on the noise | highest rate among the six other statistics | a flag after Holm, MMD left out |
|---|---|---|---|---|
| SE + WN, known | 1.00 | 0.97 | 0.075 | 0.025 |
| SE + WN, refitted | 1.00 | 0.97 | 0.050 | 0.000 |
| Per + WN, known | 1.00 | 0.88 | 0.075 | 0.025 |
| Per + WN, refitted | 1.00 | 0.90 | 0.050 | 0.000 |

Each rate is the share of the 40 series whose p-value falls below 5 %.

- **The MMD test rejects a right model.** On 88 to 100 % of the series drawn
  from the very model it checks, its p-value falls below 5 %, because each of
  its two samples is resampled with replacement on its own: on 40 pairs of
  samples from one distribution, it rejects 5 % of them as drawn, 90 % once
  each is resampled. It also reads the points of one curve as independent
  draws. The reports still show it as the 2014 system computed it, but no
  longer bold it.
- **The six other statistics are conservative.** Each rejects a right model
  on at most 3 series of 40 (7.5 %), on the noise component on at most 1.
- **The reports flag a p-value only after Holm's correction.** A model of
  two components carries twelve of these statistics, so a p-value below 5 %
  turns up by chance alone. The reports now bold one only when it stays
  below 5 % after Holm's correction over all of them. A right model is then
  flagged on at most 1 series of 40.
