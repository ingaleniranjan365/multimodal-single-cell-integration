# multimodal-single-cell-integration

![The pipeline: the competition's files become sparse rows, a truncated SVD on Spark brings them down to 128 numbers per cell, one ridge fit covers every target, and the submission has only the rows the competition scores](docs/pipeline.svg)

**A Spark pipeline for a Kaggle single-cell competition, run on all of the data.** Every cell in the body carries
the same DNA; what differs is which parts of it are open and which genes are active. The
[Open Problems – Multimodal Single-Cell Integration](https://www.kaggle.com/competitions/open-problems-multimodal)
competition measured several of these in the same cells and asked for one from another, in two tasks:

- **CITEseq**: from a cell's RNA (how active each gene is), predict the surface proteins on that cell.
- **Multiome**: from a cell's open DNA (which places on the DNA are reachable), predict its RNA.

The files are 28.84 GB of compressed HDF5 and CSV. Almost every entry solved it with scikit-learn on one machine.
This one uses PySpark, so the same steps run on a laptop, on one Kaggle machine in Spark's local mode, or on a
cluster. It started as my 2023 attempt (its files are still here, as they were) and was finished in December 2026,
with a like-for-like comparison against the standard scikit-learn solution, on one Kaggle machine and on a Dataproc
cluster.

## Try it in a few minutes, with no download

The pipeline ships with a stand-in for the competition's data: the same files, the same HDF5 layout and the same
kinds of values, only smaller, plus the real test values the competition never published, so a submission can be
scored. Its numbers say nothing about cells; they show the code works end to end.

```bash
git clone https://github.com/ingaleniranjan365/multimodal-single-cell-integration
cd multimodal-single-cell-integration && pip install -r requirements.txt     # Python 3.11 or later, and Java for Spark
./run_all.sh sample      # makes the stand-in, runs every step, scores the submission
./run_all.sh standard    # the standard scikit-learn solution on the same stand-in, scored the same way
```

On a 2-core machine, both solutions score the same on the stand-in:

| | Held-out day, both tasks | CITEseq | Multiome | Test, both tasks | Time |
|---|---|---|---|---|---|
| Spark pipeline | 0.8849 | 0.9470 | 0.7876 | 0.8819 | 1 min 53 s |
| Standard solution (scikit-learn) | 0.8849 | 0.9471 | 0.7877 | 0.8821 | 10 s |
| The average training cell | | 0.1509 | 0.1728 | | |

Spark is slower on something this small: starting it and running many small distributed passes costs more than
the arithmetic. It's built for data that doesn't fit one machine's memory.

## On all of the data

The full data runs on Kaggle's free machines, where the competition's files are already mounted, in two notebooks:

| Notebook | What it runs |
|---|---|
| [`notebooks/spark-pipeline.ipynb`](notebooks/spark-pipeline.ipynb) | this pipeline, Spark in local mode, on one Kaggle CPU machine |
| [`notebooks/standard-solution.ipynb`](notebooks/standard-solution.ipynb) | TruncatedSVD and Ridge in scikit-learn, the standard solution |

Both are written as Python files (`notebooks/*.py`) and turned into notebooks with `notebooks/build.py`. The Spark
notebook installs PySpark, fetches the `finish-the-pipeline` branch (the code it ran) and runs `./run_all.sh full`; it needs
Internet on.

With the files on your own machine instead: `./run_all.sh full path/to/files work/full`.

## Results

On all of the data, each solution on one Kaggle CPU machine (4 cores, 34 GB of memory), with the latest training day of each task
held out:

| | Held-out day, both tasks | CITEseq | Multiome | Kaggle, private | Kaggle, public | Time | Peak memory |
|---|---|---|---|---|---|---|---|
| Standard solution (scikit-learn) | 0.8071 | 0.8781 | 0.6009 | 0.7480 | 0.8022 | 1 h 28 min | 19.2 GB |
| Spark pipeline | 0.8079 | 0.8790 | 0.6016 | 0.7497 | 0.8030 | 3 h 39 min | not recorded |
| The average training cell | | 0.7776 | 0.5685 | | | | |

The two solutions score the same, within 0.002 everywhere. The Spark pipeline takes 2.5 times as long on one machine, most of
it in one SVD (below).

The Kaggle columns are late submissions, scored by Kaggle after the deadline: the standard solution 0.747970 private and
0.802153 public, the Spark pipeline 0.749749 private and 0.802975 public. The two use different test cells; the private score
is the one that ranked the competition.

The Spark row is version 2 of the Spark notebook, which ran commit
[`6a090cb`](https://github.com/ingaleniranjan365/multimodal-single-cell-integration/commit/6a090cb) with Spark's own SVD
(ARPACK). The current code uses the randomized SVD instead. On one Kaggle machine it ran out of memory (see
[What's still open](#whats-still-open)); on a Dataproc cluster it finished, [below](#on-a-cluster).

The standard solution chose 128 input directions and lambda 100,000 for CITEseq, and 64 input directions, 64 gene directions
and lambda 100 for Multiome. On the days it was fitted on it scores 0.8964 and 0.6778, so the held-out day costs it about 0.02
on CITEseq and 0.08 on Multiome. The Spark pipeline chose the same for CITEseq, and 128 input directions, 64 gene directions and
lambda 100 for Multiome; on its fitted days it scores 0.8971 and 0.6787.

### On a cluster

The same steps on a Google Cloud Dataproc cluster: a master and two workers, each an e2-highmem-4 (4 cores, 32 GB), with the
current code and its randomized SVD. [`dataproc.sh`](dataproc.sh) starts it with one command: the master downloads the
competition's files from Kaggle and prepares them, and Spark spreads the other steps over the workers.

| | Held-out day, both tasks | CITEseq | Multiome | Kaggle, private | Kaggle, public | Time |
|---|---|---|---|---|---|---|
| Spark pipeline on Dataproc, randomized SVD | 0.8068 | 0.8779 | 0.6008 | 0.7477 | 0.8019 | 1 h 16 min |
| Spark pipeline on one Kaggle machine, ARPACK | 0.8079 | 0.8790 | 0.6016 | 0.7497 | 0.8030 | 3 h 39 min |

The cluster's time includes the download from Kaggle; the four steps took 64 minutes of it. Kaggle scored its late
submission 0.747654 private and 0.801944 public: within 0.002 of the one-machine run, and of the standard solution's 0.7480
and 0.8022. The small gap most likely comes from the SVD, whose randomized directions are less exact than ARPACK's; for
Multiome the search also chose 64 input directions and lambda 1,000, instead of 128 and 100. CITEseq chose 128 input
directions and lambda 100,000, as before. On the fitted days it scores 0.8963 and 0.6777.

## How it works

**1. prepare.py: sparse rows.** The HDF5 files are dense blocks of float32. The biggest, the Multiome inputs, is
105,942 cells by 228,942 places on the DNA: 97 GB as a dense matrix, almost all zeros. Each cell becomes one row
that keeps only its non-zero values (their column numbers and values) in parquet. The files are read in slices of
rows, several at a time in separate processes. No Spark here: it's reading and writing on one machine. It also
writes, per task, each cell's day, donor and part (fit, held-out or test), and the task of every scored row.

**2. reduce.py: a randomized truncated SVD, spread over Spark.** Each task's inputs, training and test cells together, become 128 numbers
per cell: the cell written in the 128 directions that hold the most of the inputs. For Multiome the 23,418 genes
also become 64 numbers per cell, found from the training days only, so the held-out day stays honest. CITEseq's
proteins are predicted as they are.

- It's the randomized SVD that scikit-learn's `TruncatedSVD` uses, with the same settings. It starts from 138
  random directions (128 plus 10 spare). Five times, it multiplies the data by them and back, and makes them
  orthonormal each time; every round turns them further toward the directions that hold the most. Two more passes
  give a matrix small enough (columns by 138) for an ordinary SVD on one machine. That's 12 passes over the data,
  whatever its size.
- SVD doesn't centre the data, so the zeros stay zeros. Centring would turn 228,942 columns of mostly zeros into
  228,942 columns of means.
- Spark keeps the rows in memory between passes, as blocks of 4,000 cells, and each core multiplies its own
  blocks with scipy. The small matrices, 138 numbers per cell or per column, stay on the driver.
- Using the test cells' inputs here is allowed (they're given) and the standard solution does the same. No target
  ever enters this step.
- It started with Spark's own `RowMatrix.computeSVD`. That runs ARPACK until the directions are accurate to 1e-10,
  and nothing outside it can loosen that. On the 4-core Kaggle machine it took 959 s on the CITEseq inputs and 7,462 s on
  the Multiome inputs, and that run (commit `6a090cb`) is the one in the results. Directions for a ridge fit don't need ten
  digits, so the code moved to the randomized SVD. On Kaggle it took 686 s on the CITEseq inputs, against ARPACK's 959 s,
  but it didn't finish the Multiome inputs (see [What's still open](#whats-still-open)). On the Dataproc cluster it took
  430 s and 1,422 s.

**3. fit.py: one ridge fit for every target at once.** The 2023 version fitted one regression per gene: about a
minute each, for 23,418 genes. Fitting many targets on the same inputs has a closed form that does the work once:

    W = (X'X + lambda I)^-1 X'Y

X'X and X'Y are sums over cells, so Spark adds them up partition by partition and numpy solves one small system:
with 128 directions and an intercept, X'X is 129 x 129, whatever the number of targets. For each gene it gives the
same answer as fitting that gene alone.

It tries lambda from 0.01 to 100,000,000 (widened if the best is at an edge), the first 16, 32, 64 or 128 input
directions, and for Multiome the first 8, 16, 32 or 64 gene directions. Fewer directions cost nothing extra: their
X'X is a corner of the same matrix. Every model is scored on the held-out day, the best is refitted on every
training cell, and that model predicts the test.

**4. submit.py: only the rows that are scored.** `evaluation_ids.csv` lists every prediction the competition scores.
Each test cell's numbers are computed once, and for Multiome a gene's prediction is that gene's direction times the
cell's numbers, so the 23,418 genes of a cell are never all built. The file is sorted by row and written as one CSV.

**5. report.py** gathers what every step measured into `results.json` and a few lines in `summary.txt`.

## The split and the score

**The split.** The competition's test cells come from a
[later point in the time course](https://openproblems.bio/events/2022-08_neurips) than any training cell. A random
split would mix days and flatter the model, so for each task the latest training day is held out. The pipeline
finds that day in `metadata.csv` and records it.

**The score.** The competition's: for each cell, the Pearson correlation between the predicted and real values
across that cell's targets, then the mean over cells. It ignores scale and offset, so a model that gets each cell's
pattern right scores well even if every value is a little low. The leaderboard averages over every scored cell of
both tasks, so the combined held-out score weighs each task by its number of scored test cells.

Scoring 23,418 genes per held-out cell for every model tried would be slow. The predictions are sums of orthonormal
gene directions, so each of the four sums the correlation needs comes from 64 numbers per cell instead:

    sum(pred * real) = z . (V' real)      sum(pred^2) = z . z      sum(pred) = z . (V' 1)

`fit.py` scores the model it keeps the long way too, gene by gene; on the stand-in the two agree to 3e-16.

## The standard solution, and the comparison

[`notebooks/standard-solution.ipynb`](notebooks/standard-solution.ipynb) is the approach most public notebooks
started from: scikit-learn's `TruncatedSVD` and `Ridge`, following AmbrosM's public notebooks. It uses the same split, the
same score (the same code as `pipeline/common.py`, which a test checks), the same numbers of directions and the same lambdas.
The engines differ: one Python process with scikit-learn, against Spark spreading every pass over the cores. So do the
SVDs in the results: the standard solution uses scikit-learn's randomized SVD, and the Spark run (commit `6a090cb`) used
Spark's own SVD, ARPACK. The current code uses the same randomized SVD as the standard solution.

Measured on the full data:

| Step | Standard solution | Spark pipeline, one machine | Spark pipeline, Dataproc |
|---|---|---|---|
| Reading the files | slices into scipy sparse matrices, inside each task's step | 903 s: sparse parquet, 3 processes (Multiome inputs: 3.63 GB of parquet, 2.5% filled) | 465 s, 3 processes on the master |
| CITEseq inputs, SVD with 128 directions | 466 s (randomized) | 959 s (ARPACK) | 430 s (randomized) |
| Multiome inputs, SVD with 128 directions | 1,680 s (randomized) | 7,462 s (ARPACK) | 1,422 s (randomized) |
| Multiome genes, SVD with 64 directions | 157 s | 205 s (ARPACK) | 136 s (randomized) |
| Whole run | 5,257 s, peak 19.2 GB | 13,129 s | 4,541 s, with the download from Kaggle |

Of the Spark run's 13,129 s, preparing the files took 903 s, the SVD step 11,549 s (8,626 s of it in the three SVDs), the
ridge fits 236 s and writing the submission 362 s. The submission has 65,744,180 rows, 1,094 MB. The ARPACK SVD of the
Multiome inputs alone is more than half of the run. On the cluster, preparing took 465 s, the SVD step 2,716 s, the ridge
fits 298 s and the submission 388 s (written compressed: 371 MB).

In Spark's SVD, the 128 CITEseq directions keep 71.4% of the inputs' sum of squares, and the first of them correlates 0.98 with
the size of each cell's row.

## What it has found so far

- **The 2023 features were one number repeated.** The first version wrote its own PCA, batch by batch: 4,000
  columns at a time, one direction from each batch, side by side. Its output is still in `data/pca/` (57 of the 58
  batches can be read; one file is damaged), and the columns are nearly the same number 57 times: the typical pair
  of columns has a correlation of 0.75, a column can be predicted from the others with an R² of 0.82 (median), the
  first direction of them holds 71% of everything, and it correlates 0.9995 with the sum of each row's absolute
  values. The 2023 README said Spark has no truncated SVD.
  It does: `RowMatrix.computeSVD`.
- **The scoring shortcut is exact.** On the stand-in it matches rebuilding every gene to 3e-16.
- **Spark on one machine scores the same as the standard solution.** 0.7497 against 0.7480 on Kaggle's private test, and
  0.8079 against 0.8071 on the held-out day, with the same split and the same score. It took 3 h 39 min against 1 h 28 min,
  more than half of it in ARPACK's SVD of the Multiome inputs.
- **On a cluster it gives the same answer, about three times sooner.** On three Dataproc machines, with the randomized SVD,
  it scores 0.7477 on Kaggle's private test and 0.8019 public. It took 1 h 16 min with the download, against 3 h 39 min on
  one Kaggle machine: twice the cores for the Spark steps, and a faster SVD (1,422 s for the Multiome inputs, against
  ARPACK's 7,462 s).
- **The later day costs Multiome most.** Fitted days against the held-out day: 0.8964 against 0.8781 for CITEseq, 0.6778 against
  0.6009 for Multiome, for the standard solution; 0.8971 against 0.8790 and 0.6787 against 0.6016 for the Spark pipeline.
- **A linear step on SVD directions beats the average cell, but not by much on Multiome:** by 0.10 on CITEseq and 0.03 on Multiome.

## What's still open

- **The randomized SVD on one Kaggle machine.** On the Dataproc cluster the current code finished ([above](#on-a-cluster)).
  On one machine, the same code (commit
  [`a95dd14`](https://github.com/ingaleniranjan365/multimodal-single-cell-integration/commit/a95dd14)) ran on Kaggle as
  version 3 of the Spark notebook. It finished the CITEseq inputs in 686 s, then Spark's Java process died at 4,066 s,
  during the Multiome inputs (`Py4JNetworkError: Answer from Java side is empty`). There was no out-of-memory message,
  but it most likely ran out of memory: a 20 GB Spark heap, plus about 0.93 billion non-zero inputs held as blocks in
  three Python processes, on a 34 GB machine. Less memory for Spark, or smaller blocks, should let it finish there too.
- **The day gap.** The test cells are from a later day than any training cell, and nothing here models time.
  The held-out day shows how much that costs; it doesn't fix it.
- **One linear step.** Ridge on SVD directions is the honest baseline. The leading entries put non-linear models
  on top of features like these; they would fit into `fit.py` as another model to try on the held-out day.
- **Donors.** `metadata.csv` says which donor each cell came from. Nothing uses it yet, beyond reporting the
  held-out score per donor.

## Where it runs, and what it costs

| | Machine | Cost |
|---|---|---|
| Stand-in | any laptop | nothing |
| Full data | one Kaggle CPU notebook per solution | nothing: Kaggle's free compute |
| Bigger than one machine | a Dataproc cluster of three e2-highmem-4 machines, with [`dataproc.sh`](dataproc.sh) | about $2 a run: $0.73 an hour |

`dataproc.sh` runs every step on a Google Cloud cluster that deletes itself, 4 hours after it's made at most and 30 minutes
after its last job. Before it makes one, it refuses if 4 hours of it would cost more than `MAX_USD` ($4). The full data
fits one Kaggle machine; the cluster is for data that doesn't, and it's about three times faster.

```bash
PROJECT=my-project BUCKET=my-bucket ./dataproc.sh start   # the cost check, the cluster, and the whole run as one job
./dataproc.sh watch     # the job's output as it runs
./dataproc.sh get       # the results into work/dataproc/, then the cluster is deleted
./dataproc.sh kaggle    # the submission to Kaggle, as a late submission
```

It needs the competition's rules accepted on Kaggle and a Kaggle key in `~/.kaggle`. The key passes through the bucket for
the download, so the bucket must not be public (`start` checks), and the job deletes it there as soon as it has read it.

## The files

| File | What it is |
|---|---|
| `pipeline/prepare.py` | the competition's HDF5 and CSV to sparse parquet, in slices, in parallel |
| `pipeline/reduce.py` | a randomized truncated SVD on Spark, of the inputs and of the Multiome genes |
| `pipeline/fit.py` | one ridge fit for every target, chosen on the held-out day |
| `pipeline/submit.py` | the test predictions, for exactly the rows that are scored |
| `pipeline/report.py` | every step's numbers in `results.json`, and a short `summary.txt` |
| `pipeline/common.py` | the Spark session, small files, the split, the score, ridge |
| `pipeline/make_sample.py` | the stand-in, in the competition's layout |
| `pipeline/score_submission.py` | scores a submission against the stand-in's real values |
| `notebooks/` | the two Kaggle notebooks, and `build.py` that makes them from the `.py` files |
| `run_all.sh` | every step: `sample`, `full` or `standard` |
| `dataproc.sh` | starts a Dataproc cluster and the job, fetches the results, deletes the cluster |
| `dataproc_job.py` | the whole pipeline as one job on the cluster's master: the download from Kaggle, `prepare.py`, the Spark steps |
| `incremental_pca.py`, `predict_gene_expression.py`, `data/pca/` | the 2023 version and its output, kept as they were |

## Data and credit

The data is the competition's: [Open Problems – Multimodal Single-Cell Integration](https://www.kaggle.com/competitions/open-problems-multimodal),
under
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). It isn't in this repository because of its size.
The standard solution follows AmbrosM's public notebooks:
[MSCI EDA which makes sense](https://www.kaggle.com/code/ambrosm/msci-eda-which-makes-sense),
[MSCI CITEseq Quickstart](https://www.kaggle.com/code/ambrosm/msci-citeseq-quickstart) and
[MSCI Multiome Quickstart](https://www.kaggle.com/code/ambrosm/msci-multiome-quickstart).

## License

MIT. See [LICENSE](LICENSE).
