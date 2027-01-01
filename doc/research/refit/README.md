# Does the fit schedule decide which structure wins?

The search fits each candidate on a random subset of 250 points, then for
ten steps on all the data, as the 2014 system did. [run.py](run.py) reads
the depth-5 searches kept in `benchmark/results/searches/abcd_2014-depth5`
(nothing is searched again). On each of the thirteen series it refits the
twenty best distinct structures saved on all the training data, from their
own parameters, with up to 150 L-BFGS steps. [results.json](results.json)
holds every structure before and after. About two hours on a laptop.

| series | points | largest BIC fall | gap before | gap after | winner | RMSE after / before |
|---|---|---|---|---|---|---|
| airline | 129 | 0.0 | 0.5 | 0.5 | same | 1.000 |
| solar | 361 | 20.3 | 6.4 | 8.5 | same | 1.003 |
| mauna | 490 | 216.0 | 4.5 | 5.3 | same | 1.136 |
| wheat | 333 | 0.9 | 0.3 | 0.3 | same | 0.973 |
| temperature | 899 | 11.1 | 5.9 | 6.8 | same | 0.997 |
| internet | 909 | 257.4 | 3.7 | 17.1 | changed | 1.004 |
| call centre | 162 | 1.3 | 9.7 | 9.7 | same | 0.980 |
| radio | 216 | 0.0 | 2.8 | 2.8 | same | 1.000 |
| gas | 428 | 68.0 | 0.9 | 10.7 | same | 0.959 |
| sulphuric | 415 | 20.7 | 0.3 | 1.0 | changed | 1.112 |
| unemployment | 367 | 14.3 | 2.3 | 5.9 | same | 0.931 |
| births | 893 | 223.8 | 58.6 | 30.8 | same | 0.973 |
| wages | 661 | 21.8 | 16.1 | 14.9 | same | 1.002 |

Gap: BIC of the second structure minus that of the first. Lower BIC is
better.

- **Below 250 points the schedule changes nothing.** Those series are
  fitted on all their points already: the refit lowers BIC by 1.3 at most.
- **Above 250 points BIC carries the subset drawn.** The refit lowers a
  structure's BIC by up to 257 (internet), by more than 200 on mauna and
  births. It changes the winner on internet and sulphuric. The gap between
  the first two structures moves by more than 5 on internet (3.7 to 17.1),
  gas (0.9 to 10.7) and births (58.6 to 30.8).
- **The forecasts move less than the scores.** The refit winner forecasts
  better by more than 1 % on 5 series, worse on 2: mauna (+13.6 %) and
  sulphuric (+11.2 %).

On a long series, a BIC gap of a few points between two structures, or the
weights `exp(-BIC/2)` built from it, is within the noise of the fit. The
search keeps the 2014 schedule, the one its faithfulness tests compare
against.
