from pathlib import Path

import pytest

from ebruli.config import load


@pytest.mark.parametrize("p", sorted(Path("configs").glob("*.yaml")), ids=lambda p: p.name)
def test_shipped_configs_load(p):
    c = load(p)
    assert c.model.id == "Tongyi-MAI/Z-Image"
    if c.data.weights:
        assert abs(sum(c.data.weights.values()) - 1) < 1e-6


def test_typo_and_bad_values_fail(tmp_path):
    f = tmp_path / "x.yaml"
    f.write_text("train:\n  batchsize: 4\n")
    with pytest.raises(ValueError, match="train.batchsize"):
        load(f)
    f.write_text("data:\n  resolution: 1000\n")
    with pytest.raises(ValueError, match="resolution"):
        load(f)
