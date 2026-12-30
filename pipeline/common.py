"""The few things every step needs."""
import os, sys, time

from pyspark.ml.linalg import SparseVector, VectorUDT
from pyspark.sql import SparkSession
from pyspark.sql.types import ArrayType, DoubleType, IntegerType, StructField, StructType

START = time.time()


def log(msg: str) -> None:
    print(f"[{time.time() - START:7.1f}s] {msg}", flush=True)


def session(name: str) -> SparkSession:
    """Local by default; on Dataproc the cluster's own settings win, so nothing is set here."""
    b = SparkSession.builder.appName(f"msci-{name}")
    if not os.environ.get("SPARK_SUBMIT_OPTS") and "pyspark-shell" in os.environ.get("PYSPARK_SUBMIT_ARGS", "pyspark-shell"):
        b = (b.config("spark.driver.memory", os.environ.get("DRIVER_MEMORY", "4g"))
              .config("spark.sql.shuffle.partitions", os.environ.get("SHUFFLE", "32"))
              .config("spark.driver.maxResultSize", "2g"))
    s = b.getOrCreate()
    s.sparkContext.setLogLevel("WARN")
    return s


VECTORS = StructType([StructField("row", IntegerType()), StructField("features", VectorUDT())])
ARRAYS = StructType([StructField("row", IntegerType()), StructField("features", ArrayType(DoubleType()))])


def read_matrix(spark, path: str):
    """A matrix as written by prepare.py: one row per cell, a sparse vector of its values."""
    return spark.read.parquet(path)


def write_vectors(spark, rdd, path: str) -> None:
    spark.createDataFrame(rdd, ARRAYS).write.mode("overwrite").parquet(path)


def read_arrays(spark, path: str):
    return spark.read.parquet(path).orderBy("row")
