# Predicting gene activity with Spark

Every cell in your body carries the same DNA, and the difference between a skin cell and a blood cell
is which parts of it are in use. Two things can be measured in the same cell: which stretches of DNA
are open (chromatin accessibility), and how active each gene is (gene expression). The first is the
instruction that is reachable, the second is what the cell does with it.

[A Kaggle competition](https://www.kaggle.com/competitions/open-problems-multimodal) asked for the
second from the first. Its multiome part has 105,942 cells, 228,942 places on the DNA, and 23,418
genes. The cells come from four donors over ten days, and the test cells are from a later day than
any of the training cells.

Almost every entry solved it with scikit-learn on one machine. This one uses PySpark, so that the
same code runs over far more data than the competition gave. That is the point of the project.

## What it does

    HDF5 → sparse rows in parquet → truncated SVD → one ridge fit for all genes → score, submission
     90 GB            prepare.py        reduce.py            train.py              predict.py

1. **prepare.py** reads the competition's HDF5 files in slices and writes one sparse vector per cell.
   About 2% of the input values are not zero, so this alone shrinks the data by a lot.
2. **reduce.py** runs Spark's own truncated SVD (`RowMatrix.computeSVD`) on both matrices: the inputs
   become 128 numbers a cell, the targets 64. SVD never centres the data, so the sparsity survives.
3. **train.py** fits all genes in one go, through the normal equations. See below.
4. **predict.py** turns the predicted directions back into 23,418 genes, scores them the way the
   competition does, and writes the test predictions.

## Run it

The real data needs a Kaggle account and 90 GB. The pipeline ships with a stand-in of the same shape,
so you can run all four steps in a few minutes and see real numbers:

    pip install -r requirements.txt
    ./run_all.sh sample          # builds the stand-in, then runs every step

    ./run_all.sh full            # the real files, from data/raw_data/
    ./run_all.sh dataproc        # the same, on a Google Cloud cluster: see dataproc.sh

On the stand-in (4,000 cells, 20,000 places, 3,000 genes, 40 hidden factors), on two cores:

| Step | Time | Result |
| --- | --- | --- |
| prepare | 38 s | 3.0% of the values kept |
| reduce | 10 min | the first direction holds 15% of the inputs, 98% of the targets |
| train | 16 s | all 3,000 genes, four values of lambda tried |
| predict | 12 s | **0.566** per-cell correlation, against **0.316** for predicting the average cell |

## The two things this version does differently

**All genes at once.** The first version of this project trained one linear regression per gene. It
took a minute each, and there are 23,418 of them: about 16 days. The README said so, and that is why
the project stopped.

Fitting many targets on the same features has a closed form that does the work once:

    W = (X'X + lambda I)^-1 X'Y

X'X and X'Y are sums over the rows, so Spark adds them up partition by partition and the driver
solves one small system. The data is read once, whatever the number of genes. On the real feature
matrix (105,942 cells, 59 columns) one solve for all 23,418 genes took **5 seconds** on this machine.

It isn't a different model: for each gene it gives the same answer as fitting that gene alone. It is
the same work in a shape that suits it.

**A real truncated SVD.** The first version wrote its own PCA, batch by batch: 4,000 columns at a
time, keep one direction of each batch, put them side by side. Its output is still in `data/pca/`, and
it shows what goes wrong. Those 58 numbers are nearly the same number 58 times:

- the typical pair of columns has a correlation of 0.75,
- one column can be predicted from the other 57 with an R² of 0.82,
- the first direction of them holds 71% of everything, and it is the size of the row (correlation
  0.999 with the sum of the row's absolute values).

That is one piece of information in 58 places. The README of that version said that Spark has no
truncated SVD. It does: `RowMatrix.computeSVD`, in the older `mllib` API. With a `k` below a fifth of
the number of columns it never forms the big matrix, so the 65,535-column limit of
`computePrincipalComponents` doesn't apply either.

## The score

The competition scores a Pearson correlation **per cell**, averaged over cells: for each cell, how
well does the predicted pattern across its genes follow the real one? It ignores scale and offset, so
a model that gets the shape right scores well even when every value is a little low. Plain squared
error can look fine while this score is poor, which is why `predict.py` prints both this score and
the score of simply predicting the average cell.

## What is still open

- **The day gap.** The test cells are from a later day than the training cells. The competition's
  better entries correct for that; this one doesn't.
- **One linear step.** Ridge on SVD directions is the honest baseline. Gradient boosting or a small
  network on the same features scores higher, and fits into `train.py` as another step.
- **Per-donor effects.** The metadata holds the donor and the day of each cell. Neither is used here.

## The files

| File | What it is |
| --- | --- |
| `pipeline/prepare.py` | HDF5 to sparse parquet, in slices |
| `pipeline/reduce.py` | truncated SVD of both matrices |
| `pipeline/train.py` | one ridge fit for every gene |
| `pipeline/predict.py` | genes back, the competition's score, the submission |
| `pipeline/make_sample.py` | the stand-in dataset |
| `pipeline/common.py` | the Spark session and the parquet layout |
| `incremental_pca.py`, `predict_gene_expression.py` | the 2023 version, kept as it was |
| `data/pca/` | its output, which the section above measures |

MIT licensed. The data belongs to the competition, and is not in this repository.
