# Fotoğrafa bakarak çizme

**Durum: eğitimi sırada, sonucu bilinmiyor** (30 Aralık 2026). Bilinmeyen bir yer istenince serbest lisanslı fotoğrafı bulunur, model ona bakarak çizer.

- **Türkiye dersinin yerini tutar mı?** Çalışırsa mekânlarda büyük ölçüde evet: ders ~130 konu öğretir, bu her yerde işler. Gelenek, sofra, çalgı gibi konularda ve modeli indirip internetsiz kullananlarda ders yine gerekir.
- **Bugünkü Ebruli-Edit eğitimi bunu öğretmez:** o, yazıyı değiştirip gerisini aynı bırakır. Burada aynı yerin farklı fotoğraflarından çiftler gerekir (birine bak, ötekini tarifinden çiz). Türkiye fotoğraflarında birçok yerin onlarca karesi var.
- **Tek eğitimde ikisi:** yazı değiştirme + aynı yerin fotoğraf çiftleri. Ölçülen hız 5,7 sn/adım, 8.000 adım ~13 saat, 34,6 GB.
- **Eğitimsiz hızlı deneme:** çizimi boş gürültü yerine gerçek fotoğraftan başlatmak. Fotoğrafın düzenine bağlı kalır.
- **Çözülecekler:** çizim fotoğrafa çok benzerse atıf ve aynı lisans şartı (BY, BY-SA); yanlış fotoğraf gelmesi; aramaya yalnız yer adının gitmesi; gerçek kişilerin dışarıda tutulması.

## Eğitim (`edit-bak`, `urun` dalı `src/ebruli/bakis.py` ve `edit.py`)

- Halil'in kararıyla yazı değiştirme ve bakarak çizme tek eğitimde, yarı yarıya. 8.000 adım, ~13 saat.
- Çiftler: 24 yer, 1.286 serbest lisanslı fotoğraf. Yalnız tek bir yapı ya da yer olan konular; "Safranbolu evleri" gibi her karesi başka bina olanlar çıkarıldı. Birbirinin kopyası kareler eşleşmez. Çiftlerin %25'i aynı fotoğrafın iki kırpımı (kolay basamak).
- **Eğitime girmeyen dört yer:** Malabadi Köprüsü, İzmir Saat Kulesi, Kız Kulesi, Sümela Manastırı. Sınav: karlı gece, ilkbahar, suluboya; fotoğrafsız ve fotoğrafa bakarak yan yana. Ayrıca 6 tabelada yazı değiştirme.
- Giriş fotoğrafı ek kanal olarak veriliyor; başka açıdan çekilmiş fotoğraflarda bunun yetip yetmeyeceği bilinmiyor.

## Eğitim tutarsa sıradaki

1. İstekten yer adını ayırmak (aramaya yalnız bu ad gider), gerçek kişileri dışarıda tutmak.
2. Fotoğrafı bulmak ve seçmek: Galata Köprüsü'nün 76 fotoğrafından 31'i işe yaradı, otomatik bir denetim şart. Onaylanan fotoğraf saklanır.
3. Uygun fotoğraf yoksa bugünkü gibi çizmek. Çizim süresinin uzaması bekleniyor.
4. Atıf ve lisans kuralı.
