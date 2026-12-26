import runpy
from pathlib import Path

import numpy as np
import pytest


parse_matrix_data = runpy.run_path(
    str(Path(__file__).resolve().parents[1] /
        "tools" / "deepxtrace_heatmap.py")
)["parse_matrix_data"]

LOG = """
[Diagnose] Dispatch Wait Recv Cost Per Token Matrix[src_rank, dst_rank]
rank=0 [10 11]
rank=1 [12 13]
[Diagnose] Combine Wait Recv Cost Per Token Matrix[src_rank, dst_rank]
rank=0 [20 21]
rank=1 [22 23]
"""


def test_do_not_stack_different_operations_as_extra_ranks():
    with pytest.raises(ValueError, match="--matrix-index"):
        parse_matrix_data(LOG)
    np.testing.assert_array_equal(parse_matrix_data(LOG, 0),
                                  [[10, 11], [12, 13]])
    np.testing.assert_array_equal(parse_matrix_data(LOG, 1),
                                  [[20, 21], [22, 23]])


@pytest.mark.parametrize("index", [-1, 2])
def test_invalid_matrix_selection(index):
    with pytest.raises(ValueError, match="index"):
        parse_matrix_data(LOG, index)


def test_missing_rank_does_not_relabel_subsequent_rows():
    with pytest.raises(ValueError, match="rank"):
        parse_matrix_data("rank=0 [10 11 12]\nrank=2 [20 21 22]")


def test_single_matrix_and_unlabelled_rows():
    expected = [[1, 2], [3, 4]]
    np.testing.assert_array_equal(
        parse_matrix_data("[42] rank=0 [1 2]\n[42] rank=1 [3 4]"), expected)
    np.testing.assert_array_equal(parse_matrix_data("[1 2]\n[3 4]"), expected)
    assert parse_matrix_data("no data").size == 0
