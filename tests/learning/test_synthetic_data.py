import glob
import os

import pyarrow.parquet as pq
import pytest

from contracts import schemas

DATA = os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "synthetic", "data")
FILES = sorted(glob.glob(os.path.join(DATA, "*.parquet")))


def test_synthetic_files_exist():
    assert len(FILES) == 5


@pytest.mark.parametrize("path", FILES, ids=os.path.basename)
def test_synthetic_files_are_labelled_and_valid(path):
    assert os.path.basename(path).startswith("SYNTHETIC_")
    table = pq.read_table(path)
    meta = table.schema.metadata
    assert meta[b"data_label"] == b"SYNTHETIC"
    assert set(table.column("data_label").to_pylist()) == {"SYNTHETIC"}
    schemas.validate_table(meta[b"contract"].decode(), table)
