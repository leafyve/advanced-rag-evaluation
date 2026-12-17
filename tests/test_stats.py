import pandas as pd
import pytest
from rag.stats import paired


def test_paired():
    df = pd.DataFrame(
        {"qid": [1, 1, 2, 2], "system": ["x", "y", "y", "x"], "m": [0, 1, 1, 0]}
    )
    row = paired(df, "m", "x", 7).iloc[0]
    assert row.delta == row.low == row.high == 1 and row.wins == 2
    with pytest.raises(ValueError):
        paired(df.iloc[:-1], "m", "x", 7)
