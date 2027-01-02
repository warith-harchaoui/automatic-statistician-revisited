# Changelog

## Unreleased

- `doc/research/level`: why the port loses on the recent series. In its four worst
  forecasts, a smooth curve alone sets the level. The models have a zero mean, so
  the curve returns to zero. A constant offered after the search was tested under a
  protocol written first. BIC accepts it on 1 series of 13 and the error rises by
  0.6 % on the 2014 series. The search keeps its settings.
- The port's band is widened into a simultaneous one, as EpICL's already was:
  one factor per series, read off whole tails drawn from the joint covariance
  (`benchmark/joint_bands.py`). It holds 7 tails of 13 on the 2014 series and 8
  on the recent ones, where EpICL's holds 12 and 10. EpICL's band is 1.5 to 1.7
  times as wide at the median. Both `RESULTS.md` files now give the width of
  the bands.
- EpICL (Braun, Jordan, Bach and Holzmüller, December 2026) replaces TabPFN-TS
  in the benchmark. Its weights download without an account, where those of
  TabPFN-TS wait for a licence acceptance. EpICL makes 0.70 of the seasonal
  naive error on the 2014 series, 1.14 on the recent ones. The ranking now has
  27 methods.
- Both `RESULTS.md` files count the held-out tails each band holds whole. A
  90 % band aims at each step on its own: on the 2014 series, no method's
  band holds more than 5 tails of 13. EpICL's band, widened by a factor read
  off its joint draws, holds 12 there and 10 of 13 on the recent series.
- `doc/research/laplace`: whether a Laplace estimate of the evidence chooses
  other structures than BIC. It does on 6 series of 13, each time a larger
  structure, whatever the width of the prior. The forecasts favour neither
  score, so the search keeps BIC.
- `doc/research/selection`: whether the structure that forecast the training
  part best beats the BIC winner. The choice changes on 12 series of 13 and
  the error rises by 8 % on average. Bands recalibrated on the same forecasts
  cover more of the tails, at a worse interval score. The search keeps BIC and
  its Gaussian band.
- `doc/research/refit`: whether the fit schedule decides the winner.
  Refitting the structures kept by the depth-5 searches on all the data
  lowers BIC by 1.3 at most on the three series of 250 points or fewer, by
  up to 257 on the longer ones. The winner changes on internet and
  sulphuric; the forecasts move less than the scores. The search keeps the
  2014 schedule.
- The benchmark scores a series only when a method forecast every held-out
  step with a finite value. Pandas skipped a NaN step in the mean, so a
  forecast that gave up halfway scored on the steps it had. A forecast
  shorter than the horizon no longer leaves rows behind. A run with
  `--series` merges into the method's results instead of replacing them. A
  kept search is reused only for the data and settings it was run on. Every method left out is listed with its reason: operon's import
  error, TabPFN-TS's licence and the partial spectral run were dropped
  without a word before. No ranked number changes.
- `benchmark/RESULTS.md` reads the table a second way. Each RMSE is divided
  by the seasonal naive one before a geometric mean over the series. The
  leader is then compared with every other method by a paired Wilcoxon test
  under Holm's correction. Only the squared-exponential baseline of 2014 is
  separated from the leader; the port comes at 0.65 of the seasonal naive
  error, behind three foundation models. TimesFM 2.5 returns deciles only,
  so its coverage is now read against an 80 % band.
- `benchmark/recent/RESULTS.md` is published. On thirteen series whose tails
  came out in 2026, the port makes 1.28 times the seasonal naive error, the
  foundation models 0.84 to 0.89. Its claim that no model could have seen
  the tails is corrected: Timestral 1.0 and Kumo Tabular came out while
  they were published.
- A search records why each level ranks what it ranks: candidates fitted,
  out of bounds, failed, or kept though their optimiser raised, plus why the
  search stopped. A fit records why its optimiser stopped early. A search
  with a proposer no longer saves the machine's uptime as its duration.
- The API runs one analysis at a time (`AUTOSTAT_MAX_JOBS`) and answers 503
  when busy. The GUI answers 422 to malformed input, the command line
  bounds its numbers, a column name cannot choose the report folder and a
  dataset name cannot inject Markdown into the report. A fit gives torch
  back its thread count.
- The pre-push gate fails when ruff or pytest is missing instead of
  skipping them. Ruff checks that every signature is typed, tests aside.
- `doc/research/checking`: how often the model checks reject a right model.
  On series drawn from the model itself, the MMD test rejects 88 to 100 %
  of them. Each of its two samples is resampled on its own, which alone
  makes it reject two samples of one distribution 90 % of the time. The six
  other statistics stay at or below 7.5 %. A report now bolds a p-value
  only after Holm's correction over every statistic of the model, never the
  MMD, which it shows as the 2014 system computed it.
- The package now depends on `os-helper>=5.1.0`. It runs the compilers and
  the PySR worker, takes the machine lock around md2pdf, calls Ollama and
  reads the GUI strings. The lock now holds on Windows too. A compiler that
  hangs fails after 600 s instead of holding the lock forever. A PySR
  worker that exits without a readable answer warns instead of stopping the
  report. `locales/i18n.yaml` gains a `meta` section and groups its keys
  by page; the strings served stay the same.
- The local GUI refuses a post sent by another site as well as any request
  under a host name other than 127.0.0.1, localhost or ::1 (DNS rebinding).
  Before, any page open in the browser could start a run on any file of the
  machine.
- A failed search now ends the command line with status 1 and a message
  instead of a traceback. From the GUI it comes back as a 500 error
  envelope. The studio logs each failed run with its traceback, then keeps
  twenty runs at most by forgetting the oldest finished ones.
- A versioned pre-push gate (`.githooks/pre-push`) replays the CI on the
  commit being pushed. `CONTRIBUTING.md` says how to turn it on.
- `autostat.figures` now draws the report figures. It ports from
  `sprezzature-figures` the five kinds the reports use. That package has no
  public release, so the repository could not be installed from PyPI. The
  port writes static SVG or vector PDF. LaTeX includes the PDF as written,
  with no converter.
- `doc/research/optimiser`: why the port beats the 2014 forecasts. Given
  the 2014 winners (`benchmark/published/searches_2014`, from
  `gpss-research`), the port reproduces their BIC and their forecasts to
  0.0003; refitting them with L-BFGS changes nothing (the 2014 optimiser
  had converged). The port's depth-5 winners have the lower BIC on 6
  series of 13 only, yet forecast better on 8: the gain comes from the
  structures kept; BIC on the training part does not rank
  extrapolations.
- `doc/research/calibration`: the port's 90 % intervals miss because the
  forecasts are off-centre (mean standardised error above 0.5 in size on 8
  series, spread 0.91), not because the bands are narrow. Widening on the
  training part lifts coverage to 87 % but helps on 5 series and hurts on
  5; a mixture tempered at T = 10 reaches 84 % and improves the interval
  score on 8 series, T unchosen. The defaults stay.
- `benchmark/run_2026.py`: `abcd_2014_port_spectral` and
  `abcd_2014_port_breaks` rows (the periodogram starts, the detector's
  dates), `--series` to run a subset first, `--suite recent` for a second
  benchmark: thirteen public monthly series (FRED, NOAA, SILSO, GISTEMP)
  trained on 2006 to 2025 and forecast over 2026, after the foundation
  models' release (`benchmark/recent/`).
- The extrapolation benchmark scores the 2026 port of ABCD at depth 5
  (`abcd_2014_port`, `abcd_2014_port_mixture`): median standardised RMSE
  1.51 for both, second of 26 behind chronos2 (1.47), against 2.12 for
  the published 2014 predictions, better on 8 series of 13. The BIC
  mixture changes little: same median, MASE 0.99 against 1.01, error
  lower by more than 1 % on 4 series and higher on 2. Both 90 % intervals
  cover only 72 to 73 % of the held-out tails (`benchmark/RESULTS.md`).
- The technical report (`doc/`) gains the benchmark's new rows, the
  ranking of the 26 methods with their intervals, the port against 2014
  series by series. A new section covers the periodogram starts, the
  changepoint detector and the language model's proposals.
- `--breaks N` (`Experiment.break_starts`, `autostat.breaks`): a PELT
  detector with a line and the periodogram's cycle inside its cost
  proposes a `CP(Zero, C)` shift at each of its N strongest dates, plus
  its own first-level model started from one regression; BIC decides.
  On the jump family the search kept the jump on 5 seeds of 5 (grammar
  0, periodogram alone 1), median BIC 431 against 489; on the quarterly
  family it proposed nothing. Searches with dates took about 4.6 times
  as long (`doc/research/changepoints`).
- A note on changepoint detectors (`doc/research/changepoints`): a pilot
  with `ruptures` finds the jump family's date 5 times of 5, with no false
  break on the quarterly family, only when the trend and the cycle are
  inside the detector's cost; on raw values or STL components it cuts
  every cycle. The residual of the grammar's `Lin + SE + WN` hides the
  jump. Next: the detector as a proposer of dated switches.
- The proposer's prompt offers `Per(p)` only when the context names a
  cycle, dated switches only when it names an event; it asks for no other
  date. In the third proposal run, dates the model guessed kept a window
  instead of the jump on two series of three; a wrong date given cost 35
  to 67 BIC against the true one (`doc/research/propose`).
- Fixed: the same search with the same seed could keep another model on
  macOS. Apple's Accelerate solves a triangular system with one right-hand
  side differently from one call to the next at some sizes (64 or 96 rows),
  in the last bits; L-BFGS amplified that near ill-conditioned points;
  one refit of `C + WN` from one start ended 35 BIC from another. Every
  solve now goes through `model.cholesky_solve`, which pads a single
  column to two; it repeats itself exactly. Results computed before this
  fix were one draw among several on such series.
- A date may be named in a proposal, `CP(a, b, t=2014.5)`, as gemma3:12b
  writes it; the proposer keeps the model's whole answer in its history.
- A language model may date a switch: `CP(a, b, 2014.5)` starts the
  changepoint at that date, `CW(a, b, 2010, 2012)` the window between
  those dates, as `Per(0.25)` starts a period. gemma3:12b wrote them so
  unprompted in the proposal study; the prompt now offers them.
- `doc/research/propose` measures gemma3:12b's proposals on two synthetic
  families, 24 runs: on a level jump the grammar alone never finds it in
  three levels, the proposals find it on 8 runs of 9 and lower BIC by up
  to 77; on a quarterly cycle the effect is mixed. The model writes the
  shape of a context, not its numbers, so a wrong context did little harm.
- `Experiment.spectral_starts` and `--spectral N`: half the periodic starts
  begin at the data's N highest Lomb-Scargle peaks. On the forty series of
  `doc/research/recovery`, a true period is found within 5 % on 9 of 10
  instead of 4, every cycle is found and none invented. The presets keep 0.
- Fixed: torch's strong-Wolfe line search could raise `IndexError` when its
  bracket collapsed, ending a search; the fit stops there instead. A report
  on a product of two very long smooth terms crashed on `log(0)`; the
  lengthscales are combined on the log scale.
- The studio has a "Language model" field (an Ollama model name, checked
  before the run) and a card listing what the model proposed at each level,
  with whether the kept structure was among its proposals.
- Fixed: a report whose BIC is negative crashed while drawing the BIC per
  level, because the loss-curve figure keeps its axis at zero or above. The
  curve now shows the excess over the lowest BIC.
- The command line takes the business context (`--context context.yaml`)
  and a language model's proposals (`--propose gemma3:12b`); both reach the
  search through `service.analyse_series` and `analyse(..., propose=...)`.
  The proposals are logged level by level.
- `autostat.propose`: `parse` reads a structure written as text (the
  inverse of `structure_key`, checked on every 2014 level winner);
  `Proposer` asks a language model for structures at every level, from the
  span, the context and the best so far; `search(..., propose=...)` fits
  them beside the grammar's neighbours under the same score. `ollama`
  queries a local server. On airline, gemma3:12b gave five structures that
  all parse, in 51 s.
- The synthetic generator redraws parameters the search would reject as out
  of bounds; `doc/research/recovery/run.py` measures whether the search
  finds the structure that drew a series. `doc/references.bib` gains the
  newest neighbours, checked against arXiv and Crossref.
- `autostat.synthetic` draws series from the grammar: `random_structure`
  walks the rules at random, `sample` draws parameters as the search's
  starts do and samples the Gaussian process, `draw` does both. A slow test
  checks that the search finds again the yearly cycle that drew a series.
- The benchmark reports its resolution: a bootstrap over the thirteen
  series gives each median a 95 % interval and each method the share of
  resamples it leads; the methods tied with the leader are marked (15 of 24).
  `RESULTS.md` also states that the public series may sit in the foundation
  models' pretraining data and that every method sees the whole training
  part.
- `mixture_posterior` forecasts with every structure a search scored,
  weighted by `exp(-BIC / 2)` (Bayesian model averaging over the structures
  searched, the first action of the research watch). The variance follows
  the law of total variance, so the band widens where structures disagree.
  `bic_weights` is now the one place that weighs structures;
  `structure_probabilities` reads it. The benchmark gains
  `abcd_2014_port_mixture` and `cks_2013_port_mixture`; both rows of a preset
  read one search, kept in `benchmark/results/searches/` so a run resumes.
- `autostat.context`: what the business knows about a family of series
  (unit, positivity, expected cycles, dated events), read from YAML.
  `Context.search_hints()` feeds two new `Experiment` fields,
  `period_hints` and `location_hints`: half the random starts then begin
  near an expected period or a known date. BIC still decides what is kept,
  and empty hints change nothing.
- `autostat.features`: a fixed-schema row of features per series, read from
  a described model and measured against the context (expected cycles
  found or not, their size and share, changepoints near each event,
  unexpected cycles and breaks); `structure_probabilities` weighs every
  scored model by exp(-BIC/2) to give the probability of each property;
  `event_effect` measures what a dated event changed, with a 95 % interval,
  against the model's own counterfactual.
- `doc/research/context_features.md`: a literature review of
  context-conditioned time-series features.
- The studio: `autostat-gui` now opens a page that loads a file or an
  example, takes the business context, runs the search with its levels shown
  as they finish and draws the result (fit and extrapolation, components with
  their sentences and checks, context findings, structure probabilities,
  formula, downloads). Hand-drawn SVG, Tailwind compiled once, self-hosted
  Roboto, English and French. The command line's form moved to `/form`.
- `doc/research/watch-2026-11.md`: a research watch of about forty works of
  2023 to 2026 with eleven ranked actions; the README names the newest
  neighbours.
- `Experiment(hint_starts="add")` keeps the `n_rand` blind starts and adds
  `ceil(n_rand / 2)` starts that all begin at a hint, so the context no
  longer takes exploration away; `"replace"` (the default) keeps the
  previous behaviour. Written first in the vendored copy of the Ralph Loops
  forecasting project.
- With known event dates, the search also proposes each kept model plus a
  level shift `CP(Zero, Const)`, at every level and once more after the
  last one. On the synthetic jump family the jump is found 5 times out of
  5 instead of once; a wrong date creates no false changepoint
  (`doc/research/context_search/README.md`).
- The project is now under the BSD 3-Clause licence.
- The skill's triggering is measured: 14 of 14 queries that should load it
  do, none of the 7 that should not
  ([skills/autostat/evals/RESULTS.md](skills/autostat/evals/RESULTS.md),
  `measure_triggers.py` beside it).
- `autostat.smc`: AutoGP.jl (ICML 2023) ported to Python. Sequential Monte
  Carlo over kernel structures, subtree-replace and detach-attach moves,
  HMC, online `add_data`, mixture forecasts. Checked against AutoGP.jl
  v0.1.19 through `juliacall` (`tests/test_smc_julia.py`): densities,
  covariances, move ratios and predictions agree to 3e-12 or better.
- AutoGP.jl's HMC turns out to move the kernel parameters by the gradient of
  the prior alone. The port reproduces this by default.
  `HMCConfig(gradient="full")` gives the sampler the authors intended.
- Extrapolation benchmark: the paper's table recomputed from the published
  2014 forecasts, then the methods of 2026 scored on the same thirteen
  series, family by family.
- PySR and gplearn scored beside Eureqa in that benchmark. PySR stays bounded
  on the series where Eureqa fails (4.56 against 590.55). Operon's macOS
  wheel does not load, so the benchmark records its failures.
- Benchmark data stored as Parquet and rebuilt from the original repository
  by `benchmark/make_parquet.py`, which first checks the SHA-256 of every
  upstream file.
- LightGBM and the neuralforecast models tuned per series by rolling-origin
  cross-validation on the training part (skrub grid, skore evaluation).
- Report figures drawn as SVG (a Gaussian-process figure handed the
  posterior computed here) in place of matplotlib PNGs. The fonts stay
  outside the file, so a figure weighs about 40 kB.
- `examples/`: one script per example of EXAMPLES.md, beside the reports it
  writes in Markdown and in LaTeX. The thirteen published 2014 models get
  their reports there too. PySR found a formula within 1 % for 4 of the 13
  smooth components it tried.
- Reports in Markdown compiled to PDF by md2star, or in LaTeX compiled by
  `latexmk`: `describe(..., report_format=)`, `autostat --format`.
- Five surfaces over one service layer (`autostat.service`):
  - The command line moves to Click (`--format`, `--pdf/--no-pdf`), where
    `--help` and `--version` now return 0 from `main` instead of raising.
  - `autostat-gui` is a form generated by sprezzature-cli-gui that runs on
    127.0.0.1, with its strings in `locales/i18n.yaml`.
  - An HTTP API (`autostat.api`, FastAPI).
  - An MCP server (`autostat-mcp`, FastAPI-MCP, four allowlisted tools).
  - An Agent Skill (`skills/autostat`) routed by `TRIGGERS.md`.
- The GUI loads nothing from another host. sprezzature-cli-gui embeds
  Tailwind's Play build, fetched from its CDN once when the page is generated
  and cached locally. The form leaves out `--version` and `--json`.
- Every report states the formula the search found (`autostat.formula`,
  `Report.formula()`). The model is written as a sum of components, each
  component's covariance with its fitted parameters, changes of regime
  defined once. Every polynomial component, switched or not, also gets a
  closed form: the airline trend is `92.68 + 31.58 (t - 1949)`, the solar
  Maunder-minimum offset `-0.5964 w_1(t)`.
- Reports open on the data and follow the search level by level.
  `Experiment.patience` searches on past the level where BIC stops falling,
  so the report shows what going further would have found.
- `autostat.plausibility` weighs each structure by exp(-BIC/2) times a
  prior, normalised, beside its description length, after the Bayesian
  machine scientist. A prior learned from a corpus by maximum entropy stays
  experimental: on a pool the grammar reaches in two steps, it favours
  complexity.
- Every report says how much the data prefer the kept structure. Under a
  flat prior, the search path gives the posterior weight of the kept
  structure and of the next one. It tabulates the weights, then reads them in
  one of three sentences: the data barely tell the two apart, favour the kept one without ruling
  the next out, or give it almost all the weight.
- The BIC curve appears wherever BIC has something to show. A search of one
  level gets a sentence instead of a curve. An AutoGP summary has no levels,
  so it draws each structure's BIC above the lowest and says whether BIC
  ranks the structures as the posterior does. The skill's report check knows
  the AutoGP summary and accepts an absence the report explains.
- Generated reports are signed "Some Math empowered by some AI guided by some
  researchers" (`REPORT_AUTHOR`): YAML front matter in Markdown, `\author` in
  LaTeX. The project itself stays signed Warith Harchaoui.
- `assets/`: the project's logo with its variants (sizes, favicons, icons,
  social card) and a public-domain 1913 engraving of Kelvin's tide machine.
  The logo heads the README and the LISEZMOI.
- README, LISEZMOI, EXAMPLES and EXEMPLES rewritten to the project's writing
  charter, with the facts brought up to date.
- `doc/`: a technical report on the repository with a state of the art and
  65 verified references, in Markdown (md2star) and LaTeX (generated by
  Pandoc), built by `doc/build.sh`.
- Examples 3 and 6 search the full ten levels: BIC kept improving until the
  ninth level on both.
- The API and the MCP tools return the formula and the search path. They take
  `patience` and `symbolic`. The GUI builds its page once per host.
- The Agent Skill follows Anthropic's skills guide: no `<` or `>` in its
  frontmatter, worked examples, a validation script, a set of trigger
  queries, a zip built by `scripts/build_skill.py`. `tests/test_skill.py`
  holds the rules.
- Every module and function has a NumPy-style docstring. Every module is
  signed `warithmetics@deraison.ai`.

## 0.1.0, 7 November 2026

First release.

- Port of the 2014 Automatic Bayesian Covariance Discovery (ABCD) system to
  Python 3 and `torch`: kernels, grammar, greedy search, decomposition,
  English report.
- The configuration of the 2013 compositional kernel search, as a preset.
- Model checking (QQ plots, autocorrelation, periodogram, MMD) ported from the
  original's MATLAB code.
- The thirteen benchmark series and the 2014 results, with a test that
  re-scores all 130 published models.
- The command line `autostat`, with `--preset`, `--json` and `--no-check`.
