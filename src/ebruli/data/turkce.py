"""Görsele yazılacak Türkçe metinler. Hazır liste değil kalıp: aynı 80 yazı tekrar edince model harfi değil o yazıyı ezberler."""

from __future__ import annotations

import random

AD = """Ayşegül Şükrü İsmail Çağla Gülşen Ümit Öznur Işıl Tuğba Yiğit Nurşen Oğuz Selçuk Zeynep İpek Çiğdem Şeyma Hüseyin Müjde Özgür
Gökhan İlknur Tülay Kübra Doğukan Eşref Nazlı Hatice Mehmet Çetin Şule Barış Sıla Yağız Irmak Güneş Kağan İrem Buğra Nilüfer""".split()
KADIN = "Ayşegül Gülşen Öznur Tuğba Nurşen Zeynep İpek Çiğdem Şeyma Müjde İlknur Tülay Kübra Hatice Şule".split()
SOYAD = """Yıldız Çelik Öztürk Şahin Aydın Güneş Kılıç Doğan Koç Çetin Işık Özkan Şimşek Aksoy Türkmen Güler Keskin Ateş Avcı Uğur Karataş
Taşkın Bağcı Çınar Söğüt Bayındır Demir Arslan Kaya Polat Erdoğdu Yücel Özdemir Tekin Karagöz Bozkır Dağlı Sönmez Ağaoğlu""".split()
IL = """Adana Adıyaman Afyonkarahisar Ağrı Amasya Ankara Antalya Artvin Aydın Balıkesir Bilecik Bingöl Bitlis Bolu Burdur Bursa Çanakkale
Çankırı Çorum Denizli Diyarbakır Edirne Elazığ Erzincan Erzurum Eskişehir Gaziantep Giresun Gümüşhane Hakkâri Hatay Isparta Mersin İstanbul
İzmir Kars Kastamonu Kayseri Kırklareli Kırşehir Kocaeli Konya Kütahya Malatya Manisa Kahramanmaraş Mardin Muğla Muş Nevşehir Niğde Ordu Rize
Sakarya Samsun Siirt Sinop Sivas Tekirdağ Tokat Trabzon Tunceli Şanlıurfa Uşak Van Yozgat Zonguldak Aksaray Bayburt Karaman Kırıkkale Batman
Şırnak Bartın Ardahan Iğdır Yalova Karabük Kilis Osmaniye Düzce""".split()
YER = """Çınaraltı Sahil Çarşı Köşe Meydan İskele Değirmen Köprübaşı Yalı Şadırvan Gülbahçe Akçaağaç Taşköprü Yeşilyurt Bağlar Kale Çeşme
Ihlamur Dutluk İncirli Üzümlü Fındıklı Işıklar Karşıyaka Çamlık Ortaköy Kuşluk Söğütlü Zeytinlik Pınarbaşı Güneşli Çiftlik Yokuşbaşı""".split()
DUKKAN = """Kahvesi Fırını Lokantası Börekçisi Kitabevi Eczanesi Pastanesi Köftecisi Berberi Kuyumcusu Şarküterisi Oteli Pansiyonu Kasabı
Manavı Aktarı Terzisi Çiçekçisi Balıkçısı Simitçisi Muhallebicisi Dondurmacısı Kırtasiyesi Halıcısı Çaycısı Sahafı Dürümcüsü""".split()
DUKKAN += ["Çay Bahçesi", "Ev Yemekleri"]
SIFAT = """Sessiz Mavi Küçük Uzak Eski Kırık Gizli Altın Gümüş Yağmurlu Karlı Sonsuz Kayıp Yalnız Rüzgârlı Beyaz Kızıl Yeşil Tuzlu Sisli Güneşli
Üçüncü Çılgın Şanslı Büyülü Ilık Sıcak Dağınık İnce""".split()
ISIM = """Ağaç Göl Deniz Şehir Sokak Gökyüzü Bahçe Köprü Işık Güneş Gece Yıldız Rüzgâr Dağ Kuş Çiçek Ada Orman Ayna Saat Kapı Mektup Şarkı Düş
Öykü Irmak Köy Yağmur Balıkçı Gemi Çocuk""".split()
ISMIN = """Ağacın Gölün Denizin Şehrin Sokağın Gökyüzünün Bahçenin Köprünün Işığın Güneşin Gecenin Yıldızın Rüzgârın Dağın Kuşun Çiçeğin Adanın
Ormanın Aynanın Saatin Kapının Mektubun Şarkının Irmağın Köyün Yağmurun Balıkçının Çocuğun""".split()
SEYI = "Gölgesi Sesi Öyküsü Şarkısı Ötesi Sırrı Rengi Kıyısı Dili Kokusu Düşü Anısı Güncesi Ülkesi Yolculuğu Işığı".split()
ETKINLIK = ["Kitap Fuarı", "Film Festivali", "Caz Günleri", "Tiyatro Haftası", "Şiir Akşamı", "Lale Festivali", "Gençlik Konseri", "Bilim Şenliği",
            "Resim Sergisi", "Fotoğraf Sergisi", "Müzik Şöleni", "Çocuk Şenliği", "El Sanatları Fuarı", "Satranç Turnuvası", "Koşu Yarışı"]
YEMEK = ["ıspanaklı börek", "kuru fasulye", "içli köfte", "zeytinyağlı enginar", "mantı", "gözleme", "künefe", "sütlaç", "aşure", "şekerpare", "revani",
         "salep", "ıhlamur", "şalgam", "boza", "menemen", "güveç", "yaprak sarması", "kabak tatlısı", "karnıyarık", "mücver", "çiğ börek", "kaşarlı pide",
         "yoğurtlu kebap", "höşmerim", "tulumba tatlısı", "bulgur pilavı", "ezme", "çılbır", "içli pilav"]
CORBA = ["mercimek", "yayla", "tarhana", "düğün", "domates", "şehriye", "işkembe", "kelle paça", "mantar", "balık"]
GUN = "Pazartesi Salı Çarşamba Perşembe Cuma Cumartesi Pazar".split()
MEYVE = "Çilek Vişne Kayısı İncir Gül Ahududu Böğürtlen Şeftali Ayva Portakal Kızılcık Erik Dut".split() + ["Yaban Mersini"]
BAL = "Kestane Çam Çiçek Ihlamur Kekik Yayla Petek".split()
TURSU = "Salatalık Biber Lahana Fasulye Havuç Kelek Çağla".split()
ATASOZU = [
    "Damlaya damlaya göl olur", "Sakla samanı, gelir zamanı", "Güneş balçıkla sıvanmaz", "Dost acı söyler", "Gülü seven dikenine katlanır",
    "Meyve veren ağaç taşlanır", "Üzüm üzüme baka baka kararır", "Öfkeyle kalkan zararla oturur", "İşleyen demir ışıldar", "Su akar yolunu bulur",
    "Bakarsan bağ, bakmazsan dağ olur", "Komşu komşunun külüne muhtaçtır", "Acele işe şeytan karışır", "Emek olmadan yemek olmaz",
    "Dikensiz gül olmaz", "Ne ekersen onu biçersin", "Son gülen iyi güler", "Bir elin nesi var, iki elin sesi var", "Çok gezen çok bilir",
    "Gönül ferman dinlemez", "Taşıma suyla değirmen dönmez", "Söz gümüşse sükût altındır", "Ayağını yorganına göre uzat", "Körle yatan şaşı kalkar",
]
SLOGAN = [
    "Hayat güzeldir", "Önce kahve", "Az laf, çok iş", "Bugün güzel olacak", "Hadi başlayalım", "Hayal et", "Kendine iyi bak", "Müziği aç",
    "Deniz çağırıyor", "Biraz çay", "Kitap kokusu", "Yola çık", "Kahve molası", "Çay saati", "Sevgiyle yapıldı", "Şehir uyumaz", "Umut var",
    "Işığı takip et", "Düşünmeden dans et", "Yine de güzel", "Çok şükür", "Sabırla olgunlaşır", "Çılgınlar gibi eğlen", "Rüzgârı dinle",
    "Aşk olsun", "Yağmuru sev", "Gökyüzüne bak", "Küçük mutluluklar", "İçinden geldiği gibi", "Şimdi tam zamanı", "Her şey yoluna girecek",
]
DUYURU = [
    "Lütfen sessiz olunuz", "Sigara içilmez", "Dikkat, köpek var", "Park yapılmaz", "Kasa sağda", "İndirim başladı", "Taze çekilmiş kahve", "Çıkış",
    "Giriş", "Kapalıyız", "Açığız", "Hemen döneceğim", "Islak zemin", "Çimlere basmayınız", "Yangın çıkışı", "Görüşmek üzere", "Fotoğraf çekmek yasaktır",
    "Ücretsiz kargo", "Siparişiniz hazır", "Çocuklar için yavaşla", "Asansör bozuk", "Kapıyı yavaşça kapatın", "Öğrenciye yüzde yirmi indirim",
]
# Ölçümde kullanılan yazılar eğitime girmez: configs/istem_50.txt ve sample.py
SINAV = {
    "ışıklı şehir", "çiğdem'in fırını", "ışıklı köşk", "ağaç yaşken eğilir", "iyi ki doğdun çağla", "sıcak şıra", "gülümse", "uğultulu göl",
    "öğretmenler günü", "şükrü usta 1974", "yavaş yavaş", "bugün çorbamız: ezogelin", "çınaraltı sk.", "kapalıyız, yarın görüşürüz", "fındık ezmesi",
    "başardık!", "ığdır kayısısı",
}


def upper(s: str) -> str:
    """Python'un upper'ı i → I yapar; Türkçede i → İ, ı → I."""
    return s.replace("i", "İ").replace("ı", "I").upper()


def lower(s: str) -> str:
    return s.replace("I", "ı").replace("İ", "i").lower()


def capital(s: str) -> str:
    return upper(s[:1]) + s[1:]


def _dukkan(r: random.Random) -> str:
    c = r.choice
    return c([
        lambda: f"{c(YER)} {c(DUKKAN)}", lambda: f"{c(SOYAD)} {c(DUKKAN)}", lambda: f"{c(AD)} Usta", lambda: f"{c(SOYAD)} Kardeşler",
        lambda: f"{c(SOYAD)} ve Oğulları", lambda: f"{c(SIFAT)} {c(ISIM)} Kafe", lambda: f"{c(KADIN)} Teyze'nin Mutfağı", lambda: f"Tarihî {c(IL)} {c(DUKKAN)}",
        lambda: f"{c(YER)} {c(DUKKAN)} {r.randint(1925, 1999)}",
    ])()


def _sokak(r: random.Random) -> str:
    c = r.choice
    return c([
        lambda: f"{c(YER)} Sokağı", lambda: f"{c(YER)} Caddesi", lambda: f"Şair {c(AD)} Sokağı", lambda: f"{c(ISIM)} Sokağı",
        lambda: f"{c(SOYAD)} Mahallesi", lambda: f"{c(IL)} {r.randint(5, 480)} km",
    ])()


def _kutlama(r: random.Random) -> str:
    t = r.choice(["İyi ki doğdun {}", "Nice yıllara {}", "Tebrikler {}", "Hoş geldin {}", f"{{}} {r.randint(1, 60)} yaşında", "Mutlu yıllar {}"])
    return t.format(r.choice(AD))


def _menu(r: random.Random) -> str:
    y = r.choice(YEMEK)
    return r.choice([f"Günün çorbası: {r.choice(CORBA)}", f"Bugün {y} var", f"Taze {y}", f"{capital(y)} {r.randint(4, 60) * 5} TL"])


def _kitabe(r: random.Random) -> str:
    c = r.choice
    return c([
        lambda: f"{c(YER)} Köprüsü {r.randint(1850, 1960)}", lambda: f"{c(YER)} Çeşmesi {r.randint(1780, 1930)}",
        lambda: f"{c(AD)} {c(SOYAD)} Kütüphanesi", lambda: f"{c(SOYAD)} Konağı", lambda: f"{c(IL)} Müzesi",
    ])()


TURLER = {
    "dükkân": _dukkan,
    "sokak": _sokak,
    "kitap": lambda r: f"{r.choice(SIFAT)} {r.choice(ISIM)}" if r.random() < 0.5 else f"{r.choice(ISMIN)} {r.choice(SEYI)}",
    "slogan": lambda r: r.choice(SLOGAN) if r.random() < 0.5 else f"{r.choice(SIFAT)} {r.choice(ISIM)}",
    "etkinlik": lambda r: f"{r.choice(IL)} {r.choice(ETKINLIK)}",
    "kutlama": _kutlama,
    "duyuru": lambda r: r.choice(DUYURU) if r.random() < 0.7 else r.choice(["{} günü kapalıyız", "{} günleri açığız"]).format(r.choice(GUN)),
    "menü": _menu,
    "kitabe": _kitabe,
    "etiket": lambda r: r.choice([f"{r.choice(MEYVE)} Reçeli", f"{r.choice(BAL)} Balı", f"{r.choice(TURSU)} Turşusu", "Karışık Turşu", "Süzme Bal"]),
    "atasözü": lambda r: r.choice(ATASOZU),
}


def phrase(kind: str, rng: random.Random, caps: float = 0.25) -> str:
    """`kind` türünde bir yazı; `caps` olasılıkla tamamı büyük harf."""
    while lower(t := TURLER[kind](rng)) in SINAV:
        pass
    return upper(t) if rng.random() < caps else t
