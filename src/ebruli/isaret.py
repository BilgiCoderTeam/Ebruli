"""Üretilen dosyaya "yapay zekâ ile üretildi" bilgisi: PNG metin alanları ve IPTC'nin standart alanı (XMP). Görüntü değişmez."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from PIL.PngImagePlugin import PngInfo

SURUM = "2.5.0"
_XMP = """<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""
 xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreatorTool="Ebruli {surum}"
 Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>
<?xpacket end="w"?>"""


def bilgi(surum: str = SURUM) -> PngInfo:
    b = PngInfo()
    b.add_itxt("Software", f"Ebruli {surum}")
    b.add_itxt("Comment", f"Yapay zekâ ile üretildi: Ebruli {surum}, https://ebruli.art")
    b.add_itxt("XML:com.adobe.xmp", _XMP.format(surum=surum))
    return b


def kaydet(im: Image.Image, yol: str | Path, surum: str = SURUM) -> None:
    im.save(yol, "PNG", pnginfo=bilgi(surum))
