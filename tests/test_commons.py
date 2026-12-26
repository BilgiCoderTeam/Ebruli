import sys
import types
from pathlib import Path

from ebruli.data.sources import _commons, commons_ara


def page(i, width=3000, lic="CC BY-SA 4.0", mime="image/jpeg"):
    meta = {"LicenseShortName": {"value": lic}, "Artist": {"value": "<b>Ayşe</b>"}}
    return {"pageid": i, "index": i, "imageinfo": [{"mime": mime, "width": width, "thumburl": f"u{i}", "descriptionurl": f"d{i}", "extmetadata": meta}]}


def fake(monkeypatch, pages, busy_for=1):
    asked = []

    class Session:
        headers: dict = {}

        def get(self, url, params, timeout):
            asked.append(dict(params))
            busy = len(asked) <= busy_for
            j = {"error": {"code": "too-busy"}} if busy else {"query": {"pages": {p["pageid"]: p for p in pages}}}
            return types.SimpleNamespace(status_code=200, raise_for_status=lambda: None, json=lambda: j)

    monkeypatch.setattr("ebruli.data.sources.time.sleep", lambda s: None)
    monkeypatch.setitem(sys.modules, "requests", types.SimpleNamespace(Session=Session))
    return asked


def test_only_open_and_large_files_in_order(monkeypatch):
    pages = [page(4), page(1), page(2, lic="Fair use"), page(3, mime="image/svg+xml"), page(5, width=1000), page(6, width=700)]
    fake(monkeypatch, pages)
    got = list(_commons({"generator": "search"}, "simit", 10))
    assert [r.id for r in got] == ["1", "4", "5"]  # en ilgili önce; 1000 px olan ikinci turda, 700 px hiç
    assert got[0].tr[0] == "simit fotoğrafı" and got[0].attribution == "Ayşe · d1"
    assert len(list(_commons({}, "simit", 1))) == 1


def test_search_list_is_valid_and_skips_repeats(monkeypatch):
    lines = [x.split("\t") for x in Path("configs/commons_arama.tsv").read_text(encoding="utf-8").splitlines() if x[0] != "#"]
    assert len(lines) > 90 and all(len(x) == 2 and all(x) for x in lines) and len({x[0] for x in lines}) == len(lines)
    asked = fake(monkeypatch, [page(1), page(2)])
    assert [r.id for r in commons_ara()] == ["1", "2"]  # aynı dosya başka aramada da çıkınca bir kez alınır
    assert all(q["gsrnamespace"] == 6 for q in asked)


def test_a_busy_topic_is_left_for_later(monkeypatch, capsys):
    asked = fake(monkeypatch, [page(1)], busy_for=9)  # ilk konunun bütün denemeleri başarısız
    assert [r.id for r in commons_ara()] == ["1"]
    first = Path("configs/commons_arama.tsv").read_text(encoding="utf-8").splitlines()[1].split("\t")[0]
    assert "sonra denenecek" in capsys.readouterr().out and first in asked[-1]["gsrsearch"]
