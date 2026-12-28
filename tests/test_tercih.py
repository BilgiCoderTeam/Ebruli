import json
import random

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file  # noqa: E402

from ebruli.data.tercih import Preferred, pairs  # noqa: E402


def test_only_clear_cases_become_pairs(tmp_path):
    """Doğru: iki okuyucu da okudu. Yanlış: ikisi de okuyamadı. Kararsızlar ve tek yanlı istemler dışarıda."""
    asks, reads = [], []
    for i in range(40):
        asks.append({"id": f"1-{i:04d}", "istem": f"istem {i}"})
        for k, near in enumerate([[1, 1], [0.9, 0.8], [1, 0.9], [0.7, 0.7]] if i else [[1, 1]] * 4):
            ad = f"1-{i:04d}_{k}"
            save_file({"z": torch.full((16, 8, 8), float(k)).half()}, tmp_path / f"{ad}.safetensors")
            reads.append({"ad": ad, "id": f"1-{i:04d}", "yakin": near})
    for name, rows in (("istemler", asks), ("okuma", reads)):
        (tmp_path / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    tr, va = pairs(tmp_path, "train"), pairs(tmp_path, "val")
    assert len(tr) + len(va) == 39 * 2 and va and not {p[0] for p in tr} & {p[0] for p in va}
    e = Preferred(tmp_path, "train")(random.Random(0))
    assert e["z"].unique().tolist() == [0] and e["worse"].unique().item() in (1, 3) and e["caption"] in {p[0] for p in tr}
