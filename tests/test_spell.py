from ebruli.spell import spell


def test_spelling_hint_lists_the_letters():
    assert spell('Üzerinde "Kılçıksız Balık" yazan tabela') == 'Üzerinde "Kılçıksız Balık" yazan tabela. Yazının harfleri: K ı l ç ı k s ı z, B a l ı k.'
    assert spell('A sign with "İyi Yol" on it.') == 'A sign with "İyi Yol" on it. Letters of the text: İ y i, Y o l.'
    assert spell("Kapıda “Açık” yazısı") == "Kapıda “Açık” yazısı. Yazının harfleri: A ç ı k."  # telefon klavyesinin tırnağı


def test_no_text_no_hint():
    assert spell("Bir kedi") == "Bir kedi" and spell("Milano'daki bir kedi") == "Milano'daki bir kedi"
