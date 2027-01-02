# Why the port loses on recent series

The recent benchmark holds out the year 2026 on thirteen series. There,
the port's error is 1.28 times that of seasonal naive, the forecast that
repeats the last year (geometric mean,
[results](../../../benchmark/recent/RESULTS.md)). On the 2014 series it
is 0.65 times. This note reads the recent forecasts one by one, then
tests a remedy.

## Diagnosis

[diagnose.py](diagnose.py) splits each forecast into the additive terms of
the kept structure. It looks for the term that sets the level of the
series, the one with the largest mean over the last training year. It then
measures how far this term moves between the end of the training part and
the last held-out month. The script reads the kept models without
searching or fitting again. Its readings are in
[diagnosis.json](diagnosis.json).

| series | error / seasonal naive | mean error | term carrying the level | its move |
|---|---|---|---|---|
| nonfarm-payrolls | 16.75 | -4,792 | `SE` after March 2020 | -10.2 % |
| motor-vehicle-production | 2.14 | -6.4 | `SE` | -2.3 % |
| ice-cream-production | 2.12 | -8.5 | `SE` | -3.2 % |
| retail-sales | 1.48 | -41,660 | `SE` | -5.9 % |
| treasury-10-year | 1.46 | -0.58 | `C` | 0 |
| electricity-generation | 1.38 | -4.5 | `Lin` | +0.3 % |
| gasoline-price | 1.29 | -1.03 | `C` | 0 |
| housing-starts | 1.22 | -1.4 | `SE` | +0.4 % |
| crude-oil-price | 0.92 | -26.4 | `C` | 0 |
| vehicle-sales | 0.78 | +54.6 | `C` | 0 |
| global-temperature | 0.63 | -0.12 | `Lin` | +2.2 % |
| sunspot-number | 0.41 | +14.8 | `SE` | -31.2 % |
| co2-mauna-loa | 0.37 | +0.63 | `SE` | +0.5 % |

`SE` is a smooth curve, `C` a constant, `Lin` a straight line. A negative
mean error is a forecast below the truth.

- **The worst four forecasts share a mechanism.** As in 2014, the models have
  a zero mean. When a smooth curve alone sets the level, its forecast returns
  to zero, faster when the curve is short. Employment shows it best, with a
  forecast that falls from 159 to 143 million jobs in ten months while the
  true series ends at 160. On the sunspot number the same fall is right,
  because the solar cycle is coming down.
- **The break of March 2020 explains one series.** On employment, the yearly
  cycle belongs to the regime before the break. The curve that follows holds
  70 months and bends over 1.2 years. Production of motor vehicles also has a
  window in 2020, which removes the lockdown and leaves the cycle whole.
- **Prices jumped in 2026.** Oil went from 58 to 102 dollars. Timestral, the
  best foundation model of this benchmark, does not foresee these jumps
  either. Its error is 0.98 to 1.10 times that of seasonal naive on oil,
  petrol and the ten-year rate.

One series weighs more than all the others. Without employment, the mean of
the port is 1.03.

## Hypothesis and criteria, written before any measurement

**Hypothesis.** A structure without a constant forecasts a level that falls
to zero. The remedy offers `K + C` once the search has ended and lets BIC
judge, the score the search already uses (lower is better). It lowers the
forecast error.

[run.py](run.py) finishes each kept search twice, with the same restarts
and the same optimiser. The control refits the best structure `K`. When
`K` has no constant among its additive terms, a second arm fits `K + C`.
The stage keeps the lower BIC. Without the control, the gain of a mere new
fit would pass for that of the constant, since fitting again lowers BIC on
the long series ([refit](../refit/README.md)).

The measure is the RMSE of the stage divided by that of the control,
averaged over the series by a geometric mean.

1. **The 2014 series.** Their structures were not read for this diagnosis.
   The stage passes when the mean is at most 1.00 and no series gets worse
   by more than 10 %.
2. **An earlier window.** This step runs only if the first one passes. The stage
   passes it when the mean is at most 0.95 and more series improve than
   worsen, counting changes above 1 %. The window takes the monthly sources of
   the recent benchmark from January 1985 to December 2004, then forecasts
   January to October 2005. No month of it belongs to the tails of the two
   benchmarks. A source with a gap in the window is left out.
3. **The recent series** are shown but decide nothing, because the
   hypothesis comes from them.

The 2014 settings stay the defaults whatever the outcome. If the stage
passes, it becomes an option of `Experiment`. If it fails, the result is
reported here.

## Result: the stage fails its first criterion

Measured on 2 January 2027, after the protocol was committed
([results-2014.json](results-2014.json),
[results-recent.json](results-recent.json)).

| suite | constant offered | accepted by BIC | error, stage / control |
|---|---|---|---|
| 2014 | 12 of 13 | 1 (radio) | 1.006 |
| recent, shown only | 9 of 13 | 1 (retail-sales) | 0.977 |

- **The mean is above 1.00 on the 2014 series.** BIC takes the constant on
  the radio series, where the error grows by 8.8 %. The earlier window was
  therefore not run and the search keeps its settings.
- **BIC sees no use for a constant.** On nine of the ten 2014 series where a
  fit ended inside the search's bounds, BIC rises by 4.9 to 7.6 points, about
  the price of one parameter on these lengths. A series shows its level once
  and the smooth curve already explains it.
- **Employment is not repaired.** BIC refuses the constant there. Imposed, the
  constant leaves the error 3.6 % above that of the control.

## Why employment resists, looked at afterwards

[explore.py](explore.py) was written after these results were read. Its
numbers explain them without testing anything ([explore.json](explore.json)).
The search draws a constant at random over several orders of magnitude. On
employment and retail sales the optimiser then barely moves the smooth curves,
which stay wide enough to reach zero. To avoid this, the script starts the
constant at the mean of the series and brings each smooth curve down to the
spread of the data. A second fit takes the same start without the constant,
for comparison.

| series | BIC, kept | BIC, same start without `C` | BIC, with `C` | error / seasonal naive, kept | with `C` |
|---|---|---|---|---|---|
| nonfarm-payrolls | 3913.3 | 3913.3 | 3849.0 | 16.75 | 10.12 |
| retail-sales | 5359.9 | 5366.8 | 5342.3 | 1.48 | 1.16 |

- **The random start hid the constant on these two series.** With a better
  start BIC prefers it by 64 and 18 points. On the seven other recent series
  without a constant, BIC still refuses it.
- **A constant moves the fall without stopping it.** The employment forecast
  now returns to the constant, 145 million jobs, close to the mean of the
  twenty years. In the tenth month the forecast is 151 million, when the true
  series reaches 160. The error stays ten times that of seasonal naive.

For a growing series, the level belongs to its last regime. A trend that
outlives the break is another way to hold it. Either idea is a new hypothesis,
with its own protocol and series that neither benchmark has shown.
