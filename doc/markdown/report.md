---
title: "The Automatic Statistician, revisited"
subtitle: "A technical report on the repository"
author: "Warith Harchaoui"
date: "21 November 2026"
lang: en
bibliography: ../references.bib
link-citations: true
---

![Monthly airline passengers from 1949 to 1960, in thousands. This series runs through the whole report, as it ran through the 2014 paper.](../figures/data_airline.svg)

# Summary

In 2014 a program read twelve years of airline passengers and wrote, in
plain English, that the series holds a linear trend, a yearly cycle whose
amplitude grows with the trend and noise that grows too. Nobody told it to
look for a year. That program was the Automatic Statistician
[@duvenaud2013cks; @lloyd2014abcd], written in Python 2.7 and MATLAB.

This repository brings it back to life in Python 3 with `torch`. It also
ports AutoGP [@saad2023autogp] from Julia and runs the 2014 extrapolation
benchmark again, this time against the forecasting methods of 2026.

The program works in four steps:

1. Given a time series, the structure search looks for the expression over
   Gaussian-process kernels that explains the data best by the Bayesian
   information criterion (BIC) [@schwarz1978bic].
2. The search splits that expression into additive components and describes
   each one in English.
3. Each component is checked against its prior [@lloyd2015criticism].
4. A report gathers everything. It now writes the expression as a formula
   with its fitted parameters. It also says how much the data prefer the kept
   structure to the next one.

The main results:

- **The port is faithful.** The 2014 system published 130 models (13 series,
  10 search levels each). All 130 reproduce their negative log likelihood:
  twelve series to within $5\times10^{-5}$ nats, the ill-conditioned solar
  series to within $5\times10^{-3}$. The component sentences of the airline
  report match the original word for word. Two series have been searched
  again from scratch so far. On both, the ten-level search reaches a BIC at
  least as good as the published one (lower is better): airline 1108.9 against 1123.7, solar
  −872.3 against −870.3.
- **AutoGP agrees with its original.** Every deterministic quantity of the
  port matches AutoGP.jl to $10^{-12}$ or better. The comparison also turned
  up a surprise: the Hamiltonian moves of AutoGP.jl see only the gradient of
  the prior.
- **The port, searched again, forecasts better than 2014.** On the thirteen
  series, 27 methods are compared by median standardised error. The port,
  searching five levels on each training part, comes second (1.51), behind
  the foundation model Chronos-2 (1.47) [@ansari2025chronos2] and ahead of
  every other foundation model. The published 2014 forecasts score 2.12. The
  port beats them on 8 series of 13. Its worst series scores 3.30, against
  4.00 in 2014. Averaging every structure searched, weighted by BIC, changes
  little: same median.
- **The 2014 forecasts still hold up.** The published ABCD forecasts never
  fail badly: the worst series scores 4.00.
  Eureqa [@schmidt2009distilling], the symbolic-regression baseline of 2014,
  has a comparable median (2.82). Its mean climbs to 48.11 because of one
  series, where its formula extrapolates 590 times worse than the best
  method. PySR [@cranmer2023pysr], run here on the same split, stays bounded
  on that series (4.56) and has a mean of 2.76.
- **The structure search is a symbolic regression.** Its grammar builds
  kernel expressions where symbolic regression builds arithmetic ones. The
  reports now state the formula found. The section "What the formula
  contains" shows what that formula holds and what it leaves out. Eureqa,
  PySR and their successors read more easily. The structure search models
  noise and uncertainty. It also extrapolates somewhat better than PySR here.
  On smooth components, their formulas and ours complement each other.
- **Three helpers find what the 2014 search misses.** Starting periods at
  the peaks of the periodogram finds a true period on 9 synthetic series of
  10, against 4. A changepoint detector's dates let the search keep a level
  jump on 5 series of 5, against none. A language model's proposals find
  that jump too, but guess dates badly when the context gives none.

# The system

## What the search looks for

A Gaussian process (GP) [@rasmussen2006gpml] is a probability distribution
over functions. With a zero mean, as here, the covariance $k(t, t')$ fixes
it. It says how strongly the
values at times $t$ and $t'$ move together. The search builds covariances
from base kernels:

| symbol | base kernel | what it describes |
|---|---|---|
| `SE` | squared exponential | a smooth function |
| `Per` | periodic | a repeating pattern, with its period |
| `Lin` | linear | a linear trend (products of them make polynomials) |
| `C` | constant | an offset |
| `WN` | white noise | uncorrelated noise |
| `RQ` | rational quadratic (2013 grammar only) | smoothness at several scales |

Operators combine them. A sum adds independent components. A product
modulates one component by another: `Lin x Per` is a cycle whose amplitude
grows linearly. Two operators of the 2014 grammar switch between regimes:
the changepoint `CP` and the change window `CW`.

One level of the search runs as follows:

1. The grammar rewrites one subexpression of each current expression at a
   time. The rewrites are the candidates.
2. Each candidate's parameters are fitted by maximising the GP marginal
   likelihood (L-BFGS here, conjugate gradients in GPML
   [@rasmussen2010gpmltoolbox]).
3. The candidates are ranked by BIC. The best few seed the next level.

The 2014 configuration searches ten levels.

## From expression to report

The winning kernel is rewritten as a sum of products. Each product is one
additive component. The components are ordered by how much each one lowers
the cross-validated mean absolute error of extrapolation. The original's
rule system then describes each one: "An approximately periodic function
with a period of 1.0 years and with linearly increasing amplitude."

Model checking compares each component's posterior with its prior through four
statistics: quantiles, autocorrelation, periodogram and maximum mean
discrepancy [@gretton2012kernel; @lloyd2015criticism]. The report comes in two
formats, as the 2014 system wrote it. md2star turns the Markdown into a PDF.
`latexmk` compiles the LaTeX. The package draws its own figures, in SVG for
Markdown and in PDF for LaTeX.

## AutoGP: a posterior over structures

AutoGP [@saad2023autogp] grew out of Bayesian synthesis of probabilistic
programs [@saad2019bayesian]. It replaces the greedy search by sequential
Monte Carlo. The data enter in batches. A population of structures is
reweighted by how well each one predicted the batch, then resampled, then
moved by structure proposals and by Hamiltonian Monte Carlo on the
parameters. The result is a weighted posterior over structures. Their
forecasts are averaged. `autostat.smc` ports AutoGP.jl [@saad2023autogpjl].
Each heavy structure of its posterior gets the 2014 report and its checks.

## Surfaces

The same service layer answers from six places:

- a Python library
- a command line written with Click
- a local GUI generated by sprezzature-cli-gui
- an HTTP API written with FastAPI
- an MCP server (FastAPI-MCP, four tools)
- an Agent Skill, routed by `TRIGGERS.md`

# How faithful the port is

The port keeps what decides the results: the original's parameterisation,
grammar, simplification rules, initialisation heuristics, BIC parameter
count and greedy loop (`PORTING.md`). It changes three things. The
optimiser is L-BFGS. The covariances are written in `torch`, where autograd
replaces hand-written derivatives. The parallelism is new. `PORTING.md` also
documents four defects found in the original. None of them changes a
published number.

| check | result |
|---|---|
| NLL of the 130 published models | 12 series within $5\times10^{-5}$ nats, solar within $5\times10^{-3}$ |
| airline component sentences | identical to 2014 |
| gradients against finite differences | within $10^{-4}$ |
| ten-level search, final BIC (lower is better), two series so far | airline 1108.9 vs 1123.7, solar −872.3 vs −870.3 |

For AutoGP, `tests/test_smc_julia.py` loads AutoGP.jl v0.1.19 through
`juliacall` and compares the two implementations number by number:

- the joint densities of 30 structures agree to $10^{-14}$
- the covariance matrices agree to $10^{-15}$
- the densities of 400 structure moves agree to $10^{-15}$ and their density
  ratios to $4\times10^{-13}$
- the predictive moments agree to $3\times10^{-12}$

The surprise came from the gradients. On all 359 kernel parameters tested,
the gradient Gen computes equals the gradient of the parameter's standard
normal prior. The reason is that `covariance_prior` is not declared
differentiable, so the likelihood never reaches the leapfrog steps. The
Hamiltonian moves of AutoGP.jl explore the prior, where the intended sampler
explores the posterior. The port reproduces this behaviour by default
and offers the intended sampler as `HMCConfig(gradient="full")`.

# Extrapolation against the methods of 2026

The 2014 benchmark trains on the first 90 % of thirteen series and forecasts
the last 10 %. The repository first recomputes the paper's table from the
published forecasts, to within $2.2\times10^{-10}$. It then scores these
methods of 2026 on the same split:

- classical models selected by information criterion [@hyndman2002ets;
  @hyndman2008forecast; @fiorucci2016theta]
- LightGBM [@ke2017lightgbm] and deep networks [@oreshkin2020nbeats;
  @challu2023nhits], tuned by rolling-origin cross-validation on the
  training part only
- the port itself, searching five levels on the training part of each
  series, then forecasting with the best model or with the mixture of
  every structure it scored, weighted by BIC
- pre-trained foundation models, used zero-shot [@ansari2024chronos;
  @ansari2025chronos2; @das2024timesfm; @google2025timesfm25;
  @mistral2026timestral], or conditioned on lagged values of the series
  [@qu2026kumotabular; @braun2026epicl].

The score is the standardised root mean squared error (RMSE): each series'
error divided by the best error on that series. A score of 1.00 means the
method was the best on that series. A score of 2.00 means its error was twice
the best one.

| method | family | median | mean | series won |
|---|---|---|---|---|
| Chronos-2 | foundation | 1.47 | 1.65 | 1 |
| **ABCD port, best model** | structure search (2026) | **1.51** | **1.86** | 0 |
| **ABCD port, BIC mixture** | structure search (2026) | **1.51** | **1.85** | 0 |
| Chronos-Bolt (base) | foundation | 1.53 | 1.70 | 1 |
| Timestral 209M | foundation | 1.57 | 1.65 | 1 |
| EpICL on lags | foundation | 1.61 | 1.94 | 0 |
| KumoTabular on lags | foundation | 1.68 | 2.50 | 2 |
| TimesFM 2.5 | foundation | 1.72 | 2.17 | 0 |
| AutoARIMA | classical | 1.79 | 3.22 | 0 |
| N-HiTS | deep learning | 1.81 | 2.09 | 1 |
| AutoTheta | classical | 1.89 | 2.21 | 0 |
| N-BEATS | deep learning | 1.91 | 1.96 | 0 |
| AutoETS | classical | 1.96 | 2.45 | 0 |
| LightGBM on lags | machine learning | 2.08 | 4.38 | 1 |
| **ABCD 2014** | structure search | **2.12** | **2.05** | 1 |
| Spectral mixture [@wilson2013spectral] | 2014 baseline | 2.19 | 3.22 | 0 |
| **CKS 2013** | structure search | **2.48** | **2.17** | 2 |
| **Eureqa** [@schmidt2009distilling] | symbolic regression (2014 published) | **2.82** | **48.11** | 1 |
| **PySR** [@cranmer2023pysr] | symbolic regression | **2.87** | **2.76** | 0 |
| gplearn [@stephens2015gplearn] | symbolic regression | 3.60 | 8.84 | 0 |

The table is abridged from `benchmark/RESULTS.md`, which lists all 27
methods.

![Every method's median standardised error, with its 95 % interval from a bootstrap over the thirteen series. Blue: the port; orange: the published 2013 and 2014 models. Larger boxes have narrower intervals.](../figures/bench_ranking.svg)

Four readings matter.

First, the port searched again beats its own past. The published ABCD
forecasts score 2.12, the port 1.51. The grammar, the starts and the score
are the same. The port searched five levels, the 2014 system ten. Refitting the 2014
structures with the port's L-BFGS lowers BIC on two series only
(`doc/research/optimiser`): the structures its five levels keep, often
simpler than the ten-level winners, account for the gain.

![Standardised error of the published 2014 models and of the port, series by series. Green: the port does better; red: worse; grey: a tie.](../figures/bench_slope.svg)

Second, the gain is not uniform. The port does much better on unemployment
(1.40 against 3.45), airline (1.22 against 2.48) and wages (3.30 against
4.00). It does worse on call centre (3.27 against 1.20) and births (1.51
against 1.00). On call centre the evidence for the 2014 structure was
already weak, a BIC gap of 1.9 to its best rival (see "The stopping
criterion"). The port's shorter search kept another structure.

Third, thirteen series cannot separate the leaders. The bootstrap intervals of
Chronos-2, the port, the other foundation models and the classical methods
overlap: 18 methods of 27 are tied, the leader included. Measured against the
seasonal naive forecast, with Holm's correction over the comparisons, only the
squared-exponential baseline is separated. The foundation models may also have
seen these public series, held-out tails included, during pretraining. Their
rows are an upper bound. On thirteen series whose tails were published in 2026
(`benchmark/recent`), the port makes 1.28 times the seasonal naive error. EpICL
makes 1.14, the five other foundation models 0.84 to 0.89. In the port's four
worst forecasts there, a smooth curve alone sets the level. With a zero mean,
such a curve returns to zero. A constant offered after the search does not
correct this (`doc/research/level`).

Fourth, averaging over structures changes little here. The BIC mixture has
the same median as the best model. It lowers the error by more than 1 % on
4 series (wheat by 13 %, radio by 9 %) and raises it on 2 (airline by 19 %,
sulphuric by 5 %). On most series one structure takes almost all the
weight, so the mixture is the best model. The 90 % intervals of both cover
72 to 73 % of the held-out tails, Chronos-2's 80 %: the port's bands are too
narrow.

Fifth, a band that aims at each step seldom holds a whole tail. The port's
holds 2 tails of 13. Widened by one factor per series, read off tails drawn
from its joint covariance, it holds 7. EpICL's band, widened by its own
factors, holds 12 with a width of 16.5 mean one-step changes, against 9.5
for the port. The port's misses come mostly from forecasts off-centre
(`doc/research/calibration`), which a wider band does not correct.

ABCD-2014's mean (2.05) sits below its median (2.12), which bounds nothing:
on its hardest series it reaches 4.00, where N-BEATS's worst scores 2.99.
Eureqa's mean falls to 2.90 once monthly average daily calls is left out, a
single series on which its formula scores 590.55 against 1.20 for ABCD.

# The structure search as symbolic regression

## The parallel

Symbolic regression [@koza1992genetic] searches a grammar of expressions,
fits each expression's constants and selects by trading accuracy against
complexity. The structure search does the same with another grammar. Its
expressions denote covariances where symbolic regression's denote
regression functions. Marginal likelihood fits its constants. BIC plays the
role of the complexity penalty. Both problems are NP-hard
[@virgolin2022nphard], so both communities search heuristically.

| method | search space | search | selection | output | noise |
|---|---|---|---|---|---|
| Eureqa [@schmidt2009distilling] | arithmetic trees | genetic programming | accuracy-parsimony front | closed form | implicit |
| PySR [@cranmer2023pysr] | arithmetic trees, user operators | evolution with annealing | loss-complexity front | closed forms | implicit, custom loss |
| AI Feynman [@udrescu2020aifeynman; @udrescu2020aifeynman2] | arithmetic, recursively simplified | neural-guided decomposition | description length | closed form | robust (version 2.0) |
| SINDy [@brunton2016sindy] | span of a fixed library | thresholded least squares | sparsity | closed-form ODE | smoothing |
| DSR [@petersen2021dsr] | token sequences | policy gradient | reward | closed form | implicit |
| Transformers [@kamienny2022e2e; @biggio2021nesymres] | pre-training distribution | amortised decoding | fit | closed form | via training data |
| LLM-SR [@shojaee2025llmsr] | Python programs | proposals from a language model | fit | program | implicit |
| Bayesian machine scientist [@guimera2020bms] | arithmetic trees | MCMC | posterior, BIC likelihood | closed forms | Gaussian |
| CKS 2013 [@duvenaud2013cks] | kernel grammar, + and × | greedy beam | BIC | kernel, GP posterior | Gaussian |
| **ABCD 2014** [@lloyd2014abcd] | kernel grammar + CP, CW, WN | greedy beam | BIC | kernel, report, **formula** | explicit, heteroscedastic |
| AutoGP [@saad2023autogp] | kernel grammar | SMC | posterior weight | weighted kernels | Gaussian |

Symbolic-regression benchmarks [@lacava2021srbench; @defranca2025srbenchpp;
@aldeia2025srbench2; @shojaee2025llmsrbench] measure accuracy and the
recovery of known equations on regression tasks. None of them holds an
extrapolation task on real time series, the very task where the two families
differ most.

## What the formula contains

Each report now has a section called "The formula found". For the airline
series, the published 2014 model reads

$$y(t) = f_1(t) + f_2(t) + f_3(t) + f_4(t)$$

$$f_1(t) \sim \mathrm{GP}\left(0,\ 1122\,(t - 1946)(t' - 1946)\right),
\qquad f_1(t) = 92.68 + 31.58\,(t - 1949)$$

$$\begin{aligned}
f_2(t) \sim \mathrm{GP}\Big(0,\ & 21.91\,(t - 1945)(t' - 1945) \\
& \cdot \frac{\exp\left(1.924\cos\frac{2\pi (t - t')}{1.002}\right) - I_0(1.924)}{e^{1.924} - I_0(1.924)}
\cdot \exp\left(-\frac{(t - t')^2}{2 \cdot 22.98^2}\right)\Big)
\end{aligned}$$

$$f_3(t) \sim \mathrm{GP}\left(0,\ 0.285\,(t - 1943)(t' - 1943) \cdot \delta_{t t'}\right),
\qquad f_4(t) \sim \mathrm{GP}\left(0,\ 193.1\,\exp\left(-\frac{(t - t')^2}{2 \cdot 0.6787^2}\right)\right)$$

Each line answers a question a statistician would ask:

- The trend $f_1$ has a closed form, read exactly from its posterior mean:
  31.6 thousand more passengers each year.
- The cycle $f_2$ has a period of 1.002 years, with an amplitude that grows
  linearly from 1945. The data found the calendar year to within two
  thousandths of a year, less than a day.
- The noise $f_3$ grows linearly too.
- The term $f_4$ is a smooth function with a length scale of 0.68 years.

The solar series gives a more striking result. Its formula shows a change
window $w_1(t)$ from 1643 to 1716, inside which a constant
$f(t) = -0.5964\,w_1(t)$ lowers solar irradiance by 0.6 W/m². These are the
years of the Maunder minimum, when sunspots almost vanished. Nobody told the
search about them. It found them!

Every component built from constants and linear kernels gets a closed form
like these, even when a change of regime switches it on or off. Periodic
components get one too, because the periodic kernel is a sum of cosines:

$$\exp(a\cos u) = I_0(a) + 2\sum_{k \ge 1} I_k(a)\cos(k u).$$

A periodic component's posterior mean is therefore a Fourier series in the
period found. Its weights fall quickly when $a$ is small. The report
writes the series up to the harmonic after which the rest weighs less than
0.1 % of the component and marks it with $\approx$.

On the thirteen published models this gives a closed form to 16 of the 76
components: trends and offsets, the yearly cycle of the temperature series
(amplitude 4.3 degrees), the weekly and half-yearly cycles of the births
series. Three kinds of component have none: smooth components, periodic
ones modulated by a smooth kernel and noise. A draw from such a process is
no finite formula, so its covariance serves as its formula. Here the
structure search parts ways with arithmetic symbolic regression. Its
expression reads less explicitly. In exchange, the expression includes its
own uncertainty, which keeps it from extrapolating the way an unconstrained
formula does.

## Recovering a known formula

Examples 4 and 5 use synthetic monthly sales from 2016 to 2023, drawn from

$$y = 100 + 0.5\,m + 8\sin(2\pi m/12) + \varepsilon,$$

with $m$ the month index and $\varepsilon \sim \mathrm{N}(0, 2^2)$. After
five levels the search keeps `Lin + WN + Per`. A sixth level does not
improve on it. Here is the formula it reports, with $t$ in years:

$$f_1(t) = 99.63 + 6.095\,(t - 2016)$$

$$f_3(t) \approx 7.95\cos\left(2\pi (t - 2016) - 1.807\right) + 0.3961\cos\left(2\pi \cdot 2\,(t - 2016) - 0.9546\right)$$

$$f_2(t) \sim \mathrm{GP}\left(0,\ 3.578\,\delta_{t t'}\right)$$

The truth has a slope of 0.5 per month, so 6 per year, starting from 100. A
sine of amplitude 8 repeats every year. The noise variance is 4. The
search finds a slope of 6.095, an amplitude of 7.95 and a noise variance of
3.578. It also adds two things of its own: a second harmonic (5 % of the
first) and a phase offset of 0.24 radians (about two weeks). Part of both
comes from the way dates become decimal years with 365-day years, which do
not sample the months at equal steps.

## Where autostat stands among symbolic-regression tools

Symbolic regression returns a formula $y = f(t)$. Autostat, the package of
this repository, returns an expression over covariances,
$y = f_1(t) + \dots + f_n(t)$ with each $f_i$ a Gaussian process. It writes
in closed form the components that have one. The two tools answer different
questions. The benchmark shows where the difference matters, on four counts.

**Extrapolation.** The benchmark holds three symbolic-regression systems.
Each fits $y = f(t)$ on the first 90 % and continues the formula. All three
fail worst on the same series, monthly average daily calls, by amounts two
orders of magnitude apart: 590.55 for Eureqa, 74.08 for gplearn, 4.56 for
PySR. The blow-up of 2014 therefore belongs to Eureqa's formula, because PySR, a free
formula too, stays bounded. PySR's mean (2.76) and median (2.87) stay
behind those of ABCD (2.05 and 2.12, worst series 4.00). The margin is
modest and comes from one seeded run of 60 iterations per series. Operon
[@burlacu2020operon] was tried and did not run, because its macOS wheel
does not load.

**Noise.** Most symbolic-regression systems minimise squared error, so
noise is whatever is left over [@cranmer2023pysr; @lacava2021srbench]. The
grammar searched here models noise as a component of its own: white noise,
noise growing with time (`Lin x WN`), noise confined to a period by a change
of regime. The formula of the sales example reports its noise variance
(3.578 against a true 4) the way it reports its slope.

**Selection.** Symbolic regression selects on an accuracy-complexity front,
usually without a probabilistic score. The structure search selects by BIC,
an approximation of the marginal likelihood. Its closest arithmetic
counterpart is the Bayesian machine scientist [@guimera2020bms]. It also
scores expressions with a likelihood approximated by BIC and samples them by
Markov chain Monte Carlo, as AutoGP does for kernels.

**Readability.** Symbolic regression wins this one. A smooth component has
no closed form in this repository, only its covariance and a sentence ("A
smooth function"). Of the 76 components of the thirteen published models,
16 have an exact or Fourier closed form.

Symbolic regression also helps the structure search. Each component's
posterior mean is a denoised curve in one dimension, the easiest input a
symbolic regressor ever gets. On request (`symbolic=True`), PySR reads each
smooth component. Its shortest formula is shown, marked $\approx$, only if
it reproduces the component to within 1 %. The covariance remains the
model. The formula is a reading of it.

On the thirteen published models, PySR tried 13 smooth components and found
a formula within 1 % for 4 of them, with largest gaps from 0.083 to 0.72 %.
The other 9 kept their covariance. Twenty of the 76 components then read as
a formula (16 and 4). The 9 left include fast-varying curves such as the airline's
smooth term, whose length scale is 0.68 years.

Two other families suit this task less well. SINDy [@brunton2016sindy],
built for dynamical systems, expects the derivatives of a state. LLM-SR
[@shojaee2025llmsr] calls a large language model for each expression.

# Examples and search depth

`examples/` holds one script per example of `EXAMPLES.md`, with the
reports each script writes in both formats. The original configuration has
no stopping rule: it always searches `max_depth` levels. The first examples
stopped at a small fixed depth. Searching deeper found more:

| example | depth used | BIC | deeper search | BIC |
|---|---|---|---|---|
| airline, 2014 | 2 | 1236.4 (3 components) | 11 levels with patience 2, converged at level 9 | 1108.9 (4 components) |
| airline, 2013 | 3 | 1370.4 (2 components, no cycle) | 10 levels, 13 minutes | 1112.4 (yearly cycle found from level 4) |
| sales, 2014 | 3 | 458.4 (`WN + Lin x SE + Per x SE`) | converged at level 5 | 449.2 (`Lin + WN + Per`, the generating formula) |

The sales series of examples 4 and 5 is synthetic: a linear trend, a yearly
sine and Gaussian noise. At three levels the search approximates it with
smooth terms. At five it finds `Lin + WN + Per`, the very formula the data
were drawn from. A sixth level does not improve on it. The examples now
search until BIC stops falling, then two levels further, up to twenty
(patience 2, described below). The published 2014 models of
examples 2 and 8 come from the full ten-level search and need no extension.

# The stopping criterion

The 2014 configuration always searches ten levels and keeps the lowest BIC.
The thirteen published searches show what that choice buys. For each
series, the table below gives five things:

- the level kept
- the level where its structure first appeared (the levels in between only
  refit its parameters)
- the gap to the best different structure, read on the Kass and Raftery
  scale [@kass1995bayes]
- what a rule stopping after one level without a BIC fall above 0.1 would
  have done (patience 1), then the same rule with two levels (patience 2)
- the number of components, with the number of closed forms in brackets

| series | kept level | structure first reached | best rival (ΔBIC) | patience 1 | patience 2 | components (closed forms) |
|---|---|---|---|---|---|---|
| 01-airline | 10 | 7 | 6.2 (strong) | stops at 10, same model | does not stop | 4 (1) |
| 02-solar | 10 | 9 | 4.5 (positive) | does not stop | does not stop | 8 (2) |
| 03-mauna | 10 | 7 | 38.5 (very strong) | does not stop | does not stop | 5 (0) |
| 04-wheat | 10 | 5 | 6.0 (strong) | stops at 8, same model | stops at 9, same model | 4 (1) |
| 05-temperature | 9 | 6 | 5.2 (positive) | stops at 8, same model | stops at 9, same model | 4 (2) |
| 06-internet | 10 | 10 | 26.3 (very strong) | stops at 7, worse model (+29.2) | stops at 8, worse model (+29.2) | 7 (1) |
| 07-call-centre | 10 | 10 | 1.9 (barely worth mentioning) | does not stop | does not stop | 6 (2) |
| 08-radio | 8 | 5 | 3.5 (positive) | stops at 7, same model | stops at 8, same model | 6 (2) |
| 09-gas-production | 10 | 10 | 4.6 (positive) | does not stop | does not stop | 7 (0) |
| 10-sulphuric | 10 | 8 | 18.7 (very strong) | does not stop | does not stop | 9 (1) |
| 11-unemployment | 9 | 5 | 66.3 (very strong) | stops at 10, same model | does not stop | 6 (1) |
| 12-births | 5 | 5 | 2.3 (positive) | stops at 6, same model | stops at 7, same model | 4 (2) |
| 13-wages | 10 | 8 | 11.4 (very strong) | stops at 7, worse model (+11.4) | does not stop | 6 (1) |

![BIC per level of the published airline search. The structure settles at level 7. The last three levels only refit it.](../figures/bic_airline.svg)

![BIC per level of the published internet search. BIC stays flat for two levels, then a structure better by 29 BIC appears at level 10.](../figures/bic_internet.svg)

The table supports four findings.

- **Ten levels are sometimes too few.** On internet, call-centre and
  gas-production, the kept structure appears at level 10, the last one, so the
  search was still changing the expression when it was cut. On solar it
  appears at level 9.
- **A flat BIC is no proof of convergence.** Stopping at the first level
  without improvement would have kept a worse model on two series: internet
  by 29.2 (very strong evidence against it) and wages by 11.4. Two levels
  of patience repair wages but not internet, where the search stalls for two
  levels before finding a much better structure.
- **Much of the depth goes into refitting.** On nine series the kept
  structure is found by level 8. The later levels only refit its
  parameters. On six of them that refit is worth 5.5 BIC or less. It is
  worth 9.3 on sulphuric, 35.5 on mauna and 44.2 on unemployment. On those
  three, the random restarts find better parameters for an expression the
  search already has. Depth buys optimisation as well as structure.
- **The last level is not always the best.** On temperature, radio,
  unemployment and births, the kept model comes from an earlier level. The
  later levels, restarted from random initialisations, fitted no better.

The evidence for the kept structure against its best rival is very strong on
five series, strong on two and positive on five. On call-centre it is barely
worth mentioning (1.9): two expressions explain the data about
equally well. Read that report as one of the two.

The examples in `examples/` therefore search until BIC has not fallen by
0.1 for two levels in a row, with at most twenty levels, then report the
levels past the best one. Each report has a section "Search path and
stopping criterion" with the BIC curve, the table above for its own search
and these readings. When the search ran a single level, the report says
there is no curve to draw.

## How much the data prefer the kept structure

A gap in BIC is hard to feel. How much more likely is the kept structure
than its rival when the gap is 1.9? Or 4.6?

Half the BIC approximates minus the log of the marginal likelihood. So
$\exp(-\mathrm{BIC}/2)$ is, up to a constant shared by all structures, how
likely each structure makes the data. Give every structure the same prior
weight and normalise over the structures the search met, each with its lowest
BIC. Each structure then has a posterior weight. The Bayesian machine
scientist [@guimera2020bms] weighs its arithmetic expressions the same way.

The order of magnitude checks out by hand. A gap of 4.6 gives a ratio of
$\exp(-2.3) \approx 0.10$, so the rival is ten times less likely than the kept
structure. The sales example of `EXAMPLES.md` shows exactly that, with
weights of 0.899 for `Lin + WN + Per` and 0.092 for `Lin + WN + Per x SE`.
On the published call-centre search, the gap of 1.9 gives 0.713 to the kept
structure and 0.281 to the next.

Each report now states these two weights in one sentence and reads them on
three levels, according to the rival's weight:

- above 0.25, the data barely tell the two structures apart (call-centre)
- between 0.05 and 0.25, the data favour the kept one without ruling the
  next out (sales)
- below 0.05, the kept structure takes almost all the weight

The section "Search path and stopping criterion" adds the table of weights
for every structure met with a weight of at least 0.001.

AutoGP needs a different picture, because it has no search levels and so no
BIC curve. Its summary report draws one horizontal stem per structure kept
by the posterior. The stem is as long as that structure's BIC above the
lowest and carries the structure's posterior weight as a label. A sentence then says whether BIC agrees
with the posterior on which structure comes first. With a single structure,
the summary says there is no BIC to compare.

# Helping the search find what it misses

The 2014 search finds what its starts and its grammar let it reach. Three
measurements in `doc/research/` test helpers that propose starting points.
BIC still decides what is kept. An empty proposal changes nothing.

## Periodogram starts

`autostat.synthetic` draws series from the grammar itself, so the true
structure is known. On forty such series the 2014 starts found 7 cycles of
10 and the right period, within 5 %, on 4. The cause is the starts: they
draw a period around one year, a week or a day. On monthly data only
the year is in range. Starting half the periods at the highest peaks of the
Lomb-Scargle periodogram (`--spectral N`) finds every cycle, the right
period on 9 of 10. It invents none.

![Cycles found and periods recovered on forty series drawn from the grammar, with the 2014 starts and with periodogram starts.](../figures/recovery_slope.svg)

## A changepoint detector

On a synthetic series with a level jump, the grammar alone never kept the
jump in three levels: it smoothed it with an `SE` term. A detector (PELT
with a line and the periodogram's cycle inside its cost) now proposes a
`CP(Zero, C)` shift at each of its strongest dates (`--breaks N`). The
search kept the jump on 5 series of 5, within 0.08 years of the truth.
On three it ended on the true structure, 67 to 83 BIC below the grammar.
On a series with a cycle and no jump the detector proposed nothing, so the
search was unchanged. The cost: searches took 4.6 times as long.

![Final BIC on five series with a level jump: the grammar alone, with periodogram starts, with the detector's dates.](../figures/breaks_slope.svg)

Run on the thirteen series of 2014, the detector's strongest date falls
within half a percent of the span from a published switch on solar,
call centre and radio. On solar it finds both ends of the Maunder minimum
window, which the 2014 search found by itself.

## A language model's proposals

`--propose gemma3:12b` asks a local language model for structures at every
level, from the span, the business context and the best structure so far.
They are fitted beside the grammar's and scored by the same BIC. On the
jump family the proposals found the jump on 8 runs of 9 and lowered BIC by
up to 77. On a quarterly cycle the effect was mixed. Told a date, the model
writes it as `CP(a, b, 2014.5)`. Not told one, it guesses. Its guesses
kept a window instead of the jump on two series of three. The detector does
the same job from the data alone.

# Limits

- **Cost.** Exact GP inference grows with the cube of the number of points,
  so the series are binned to 1,000 points. The full airline search took 4.1
  hours on six processes. The five-level searches of the benchmark took 30.5
  hours of computation for the thirteen series. Scalable bounds
  [@kim2018scaling] and Bayesian optimisation over the grammar
  [@malkomes2016bayesian; @bitzer2022structural] search with fewer
  evaluations. Neither is ported.
- **Intervals.** The port's 90 % forecast intervals cover 72 % of the
  held-out tails. The mixture over structures does not widen them enough.
- **Selection.** BIC explains the training part without ranking forecasts. Two
  other scores were tried on the structures the searches kept: a Laplace
  estimate of the evidence (`doc/research/laplace`), then the error on
  forecasts of the training part (`doc/research/selection`). The held-out
  tails are forecast no better by either.
- **One input.** The search handles one time input. Multivariate grammars
  [@duvenaud2011additive] and structure shared across series
  [@hwang2016relational] are not ported.
- **Formulas.** Without PySR, or when no short formula comes within 1 %,
  smooth components keep their covariance as their formula.
- **Benchmark.** Thirteen series cannot rank the leading methods: 18 of
  27 are tied. AutoGP.jl, GPy-ABCD [@fletcher2021gpyabcd], AutoBNN
  [@koster2024autobnn] and Moirai [@woo2024moirai] did not install on the
  benchmark machine.

# Related work not compared

Neural kernel networks learn kernel sums and products by gradient descent
[@sun2018nkn]. Spectral mixtures fix a flexible form [@wilson2013spectral].
Language models now propose kernels [@suwandi2025cake], propose
probabilistic programs [@li2024boxlm] or judge fits from plots
[@lee2025multimodal]. Gallifrey reimplements AutoGP in JAX for astronomy
[@boettner2025gallifrey]. @steinruecken2019automatic summarise the
Automatic Statistician project. The project's grammar descends from the matrix
decomposition grammar of @grosse2012compositionality. Bayesian symbolic
regression [@jin2019bsr; @guimera2020bms] is the closest arithmetic
counterpart to a posterior over structures.

# References
