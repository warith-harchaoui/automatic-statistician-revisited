# Does a Laplace estimate of the evidence choose other structures than BIC?

BIC charges every parameter of a model the same price, `log n`. The
evidence is the probability of the data once the parameters are averaged
out. Its Laplace approximation reads the price of a parameter off the
curvature of the likelihood at the fit: a parameter the data leave free
costs almost nothing, a parameter they pin to a narrow band costs more.

On each of the thirteen series, [run.py](run.py) takes the structures the
depth-5 search kept and refits them on all the training data, as
[refit](../refit/README.md) does. It then ranks them by BIC and by the
evidence. [results.json](results.json) holds both scores for each
structure. The approximation needs a prior: a Gaussian centred at the
fit, with a standard deviation of 1, 2 or 5 on each parameter.

The six series where the evidence picks another structure, at a standard
deviation of 2:

| series | structures compared | parameters, BIC to Laplace | BIC given up | log evidence gained | RMSE, Laplace / BIC | log score gained per point |
|---|---|---|---|---|---|---|
| solar | 13 | 13 to 17 | 9.6 | 1.1 | 0.960 | 0.346 |
| mauna | 10 | 16 to 18 | 5.3 | 0.2 | 1.023 | -0.044 |
| temperature | 9 | 6 to 15 | 25.8 | 5.8 | 1.001 | -0.009 |
| radio | 11 | 12 to 15 | 2.8 | 2.7 | 1.088 | 0.000 |
| gas | 14 | 17 to 29 | 13.1 | 9.4 | 1.059 | 0.026 |
| sulphuric | 12 | 22 to 26 | 10.3 | 5.6 | 0.550 | 0.108 |

RMSE and log score (the log density the forecast gives the held-out values)
are measured on the held-out tail. Airline, wheat, internet, call centre,
unemployment, births and wages keep their BIC winner.

- **The evidence prefers larger structures.** Each of its six choices has
  more parameters than the BIC winner, up to 29 against 17 on gas.
- **The width of the prior does not matter here.** Standard deviations of 1,
  2 and 5 pick the same structure on all thirteen series.
- **The forecasts do not favour either score.** The evidence lowers the error
  on sulphuric and solar, raises it on mauna, gas and radio. Over the
  thirteen series the error falls by 4 % on average (geometric mean). Without
  sulphuric it rises by 1 %.

The search therefore keeps BIC, the score the 2014 system used.

The comparison has limits. It reranks structures that a search led by BIC
had kept: a structure that only the evidence would like never enters it.
The prior is centred at the fit, so a parameter pays for its precision and
nothing for an unlikely value. At some fits the likelihood still curves
downwards in one direction, where the approximation has no value. This
excludes at most three structures per series (births), none of them a BIC
winner. On wages, the BIC winner has a length scale driven to `exp(-351)`,
at which automatic second derivatives are undefined. Finite differences of
the gradient replace them there.
