from ebruli.ad import adaylar, buyuk, tani

BILINEN = {"Barış Manço": "Türk Anadolu rock müziği sanatçısı (1943–1999)", "Kız Kulesi": "İstanbul'da bulunan tarihî kule"}


def sor(b):
    return {x: BILINEN[x] for x in b if x in BILINEN}


def test_ad_taninir():
    assert buyuk("ışık") == "Işık" and buyuk("iZMİR") == "İzmir"
    assert tani("barış manço sahnede", sor) == "Barış Manço (Türk Anadolu rock müziği sanatçısı) sahnede"
    assert tani("Kız Kulesi'nde gün batımı", sor) == "Kız Kulesi (İstanbul'da bulunan tarihî kule)'nde gün batımı"


def test_dokunulmayanlar():
    for t in ['Üzerinde "barış manço" yazan tabela', "barış, manço", "barış içinde yaşayan insanlar", "kedi"]:
        assert tani(t, sor) == t
    assert len(adaylar("a b c d e f g h i j k l m n o p r s t u v y z " * 2)) <= 50


def test_ag_yoksa_istek_aynen():
    def bozuk(_):
        raise OSError

    assert tani("barış manço", bozuk) == "barış manço"
