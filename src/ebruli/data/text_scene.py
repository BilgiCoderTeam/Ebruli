"""Türkçe yazılı gerçekçi sahneler (Blender Cycles). Yazı harfi harfine bilinir; ışık, gölge, doku ve perspektif gerçektir.

    python -m ebruli.data.text_scene varlik                       # CC0 doku ve ışık haritaları (Poly Haven), data/sahne
    python -m ebruli.data.text_scene uret --n 3000 --part 0/2     # data/sahne_uretim; yarıda kalırsa sürer

bpy yalnız burada gerekir: ayrı bir Python 3.13 ortamında `uv pip install bpy==5.3.1 pillow numpy contourpy`.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import tempfile
import traceback
import urllib.request
from collections.abc import Callable
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

from .text_render import pick_font, small_caps
from .turkce import capital, lower, phrase, upper

RENK = {
    "beyaz": "#f4f1ea", "siyah": "#17171a", "kırmızı": "#b3131f", "lacivert": "#15264a", "sarı": "#efb81a", "yeşil": "#1d5b3a", "turkuaz": "#11918f",
    "turuncu": "#d9621a", "mor": "#54317f", "krem": "#e8dabb", "kahverengi": "#4a2c1a", "pembe": "#e08aa4", "bordo": "#5e1020", "gri": "#7d8084",
}
# Poly Haven kimlikleri (CC0). Değer: açıklamada geçecek ad
DUVAR = {
    "tuğla": ["red_brick_03", "brick_wall_001", "brick_wall_006", "dark_brick_wall", "medieval_red_brick", "mixed_brick_wall", "painted_brick"],
    "sıvalı": ["beige_wall_001", "blue_plaster_wall", "painted_plaster_wall", "plastered_wall_02", "white_plaster_02", "yellow_plaster", "worn_plaster_wall"],
    "taş": ["castle_brick_07", "stone_brick_wall_001", "large_sandstone_blocks_01", "plastered_stone_wall", "medieval_blocks_03", "stacked_brick_wall"],
    "beton": ["concrete_wall_001", "concrete_wall_006", "concrete_wall_008", "concrete_panels"],
    "ahşap": ["weathered_planks", "blue_painted_planks", "white_planks_clean", "wood_plank_wall", "dark_wooden_planks", "green_rough_planks"],
}
MASA = {
    "ahşap masa": ["wood_table_001", "wood_table_large", "oak_veneer_01", "walnut_veneer", "old_wood_floor", "wood_table_worn", "dark_wood"],
    "mermer tezgâh": ["mermer"],
    "keten örtü": ["rough_linen", "hessian_380"],
}
LEVHA = ["oak_veneer_02", "american_walnut_veneer", "stained_pine", "coated_pine_02", "weathered_brown_planks", "dark_wood", "old_planks_02", "cherry_veneer"]
KUMAS = ["cotton_jersey", "rough_linen", "stretch_poplin", "crepe_satin"]
TAS = ["mermer", "mermer", "concrete_wall_008", "granite_tile_03"]
MERMER = {"beyaz": ("#e9e6e0", "#8d8b88"), "siyah": ("#1b1b1d", "#8a8580"), "yeşil": ("#24392f", "#9db3a5"), "krem": ("#ddcfb4", "#a58a63")}
ISIK = {  # Poly Haven etiketi → açıklama; sırayla ilk uyan
    "night": ["gece", "gece ışıkları"], "studio": ["stüdyo ışığı", "yumuşak stüdyo ışığı"], "sunrise-sunset": ["gün batımı ışığı", "alçak, sıcak güneş ışığı"],
    "indoor": ["iç mekân ışığı", "loş iç mekân"], "overcast": ["bulutlu gün, yumuşak ışık", "kapalı hava"], "clear": ["güneşli gün", "parlak gün ışığı"],
    "partly cloudy": ["gün ışığı", "yarı bulutlu gün"],
}
NEON = {
    "kırmızı": "#ff2a2a", "turkuaz": "#23e6e0", "pembe": "#ff4fa8", "sarı": "#ffd23c", "mor": "#9a4dff", "yeşil": "#3cff7a", "turuncu": "#ff8a24",
    "beyaz": "#fff1dc",
}
# Google Fonts (OFL). Türkçe harfi eksik olanı `fonts()` zaten eler
YAZI = """abrilfatface/AbrilFatface-Regular alfaslabone/AlfaSlabOne-Regular anton/Anton-Regular archivoblack/ArchivoBlack-Regular
courgette/Courgette-Regular kaushanscript/KaushanScript-Regular lobster/Lobster-Regular pacifico/Pacifico-Regular
righteous/Righteous-Regular russoone/RussoOne-Regular greatvibes/GreatVibes-Regular
poppins/Poppins-Bold poppins/Poppins-Medium lato/Lato-Black lato/Lato-Regular barlow/Barlow-SemiBold sacramento/Sacramento-Regular
kalam/Kalam-Bold patrickhand/PatrickHand-Regular
limelight/Limelight-Regular vt323/VT323-Regular
paytoneone/PaytoneOne-Regular playfairdisplaysc/PlayfairDisplaySC-Bold
allura/Allura-Regular alexbrush/AlexBrush-Regular grandhotel/GrandHotel-Regular
playball/Playball-Regular damion/Damion-Regular marckscript/MarckScript-Regular badscript/BadScript-Regular
ptserif/PT_Serif-Web-Bold firasans/FiraSans-Bold firasanscondensed/FiraSansCondensed-SemiBold sairastencilone/SairaStencilOne-Regular
boogaloo/Boogaloo-Regular audiowide/Audiowide-Regular
berkshireswash/BerkshireSwash-Regular fondamento/Fondamento-Regular galindo/Galindo-Regular
ibmplexserif/IBMPlexSerif-Bold ibmplexmono/IBMPlexMono-SemiBold spectral/Spectral-Bold crimsontext/CrimsonText-Bold cardo/Cardo-Bold""".split()
EL_YAZISI = """AlexBrush Allura BadScript BerkshireSwash Courgette Damion GrandHotel GreatVibes KaushanScript Lobster MarckScript
Pacifico Playball Sacramento""".split()  # tamamı büyük harf okunmaz
TEK_CIZGI = "BadScript Damion GrandHotel Kalam MarckScript PatrickHand Sacramento".split()  # neon tüpü gibi duranlar
INCE = {"AlexBrush", "Allura", "BadScript", "GreatVibes", "Sacramento"}  # kılcal çizgi: yalnız yazının büyük göründüğü sahnelerde
BOYUT = [(1024, 1024), (1152, 896), (896, 1152), (1216, 832), (832, 1216), (1344, 768), (768, 1344)]


# --- Varlıklar -------------------------------------------------------------------------------------------------------


def _get(url: str) -> bytes:
    from .sources import USER_AGENT

    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": USER_AGENT}), timeout=120) as r:
        return r.read()


def download(out: Path) -> None:
    """Dokular 2K, ışık haritaları 2K. `liste.json`: fiziksel boy (m) ve ışık türü."""
    from concurrent.futures import ThreadPoolExecutor

    api = "https://api.polyhaven.com"
    tex, hdr = (json.loads(_get(f"{api}/assets?t={t}")) for t in ("textures", "hdris"))
    want = {t for d in (DUVAR, MASA) for v in d.values() for t in v} | set(LEVHA) | set(KUMAS) | set(TAS) - {"mermer"}
    want.discard("mermer")
    meta: dict = {"doku": {}, "isik": {}}
    jobs: list[tuple[str, Path]] = []
    out.mkdir(parents=True, exist_ok=True)
    for t in sorted(want):
        f = json.loads(_get(f"{api}/files/{t}"))
        names = {"diff": next(k for k in ("Diffuse", "col_1", "col_01", "coll1", "diffuse") if k in f), "rough": "Rough", "nor": "nor_gl"}
        for k, n in names.items():
            jobs.append((f[n]["2k"]["jpg"]["url"], out / f"{t}_{k}.jpg"))
        meta["doku"][t] = tex[t]["dimensions"][0] / 1000
    for tag in ISIK:
        ids = sorted((h for h, v in hdr.items() if tag in v["categories"] and next(x for x in ISIK if x in v["categories"]) == tag),
                     key=lambda h: -hdr[h]["download_count"])
        for h in [i for i in ids if "pure skies" not in hdr[i]["categories"]][:8]:
            jobs.append((json.loads(_get(f"{api}/files/{h}"))["hdri"]["2k"]["hdr"]["url"], out / f"{h}.hdr"))
            meta["isik"][h] = tag

    def fetch(j: tuple[str, Path]) -> None:
        if not j[1].exists():
            tmp = j[1].with_suffix(".y")
            tmp.write_bytes(_get(j[0]))
            tmp.rename(j[1])

    def font(f: str) -> None:
        to = Path("data/fonts") / f"{f.split('/')[1]}.ttf"
        if not to.exists():
            try:
                to.write_bytes(_get(f"https://raw.githubusercontent.com/google/fonts/main/ofl/{f}.ttf"))
            except OSError as e:
                print(f"yazı tipi yok: {f} ({e})")

    Path("data/fonts").mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(8) as pool:
        list(pool.map(fetch, jobs))
        list(pool.map(font, YAZI))
    (out / "liste.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    print(f"{len(meta['doku'])} doku, {len(meta['isik'])} ışık haritası, {sum(f.stat().st_size for f in out.iterdir()) / 1e6:.0f} MB")


# --- Yazı yerleşimi ve baskı (yalnız PIL) ----------------------------------------------------------------------------


def split_lines(text: str, n: int) -> list[str]:
    """En uzun satırı en kısa tutan `n` satırlık bölme."""
    words = text.split()
    best: list[str] | None = None

    def go(i: int, left: int, acc: list[str]) -> None:
        nonlocal best
        if left == 1:
            cand = [*acc, " ".join(words[i:])]
            if best is None or max(map(len, cand)) < max(map(len, best)):
                best = cand
            return
        for j in range(i + 1, len(words) - left + 2):
            go(j, left - 1, [*acc, " ".join(words[i:j])])

    go(0, min(n, len(words)), [])
    return best or [text]


def wrap_for(text: str, aspect: float) -> list[str]:
    """Kutunun en-boy oranına en yakın satır sayısı."""
    def off(ls: list[str]) -> float:
        return abs(math.log(max(map(len, ls)) * 0.55 / (len(ls) * 1.2) / aspect))

    return min((split_lines(text, n) for n in range(1, min(6, len(text.split())) + 1)), key=off)


def fit(d: ImageDraw.ImageDraw, lines: list[str], font: str, w: float, h: float) -> tuple[ImageFont.FreeTypeFont, tuple[float, ...], int]:
    lo, hi = 8, int(h)
    t = "\n".join(lines)
    while lo < hi - 1:
        m = (lo + hi) // 2
        b = d.multiline_textbbox((0, 0), t, font=ImageFont.truetype(font, m), align="center", spacing=m // 5)
        lo, hi = (m, hi) if b[2] - b[0] <= w and b[3] - b[1] <= h else (lo, m)
    f = ImageFont.truetype(font, lo)
    return f, d.multiline_textbbox((0, 0), t, font=f, align="center", spacing=lo // 5), lo


def stamp(text: str, font: str, size: tuple[int, int], fill: float = 0.8) -> tuple[Image.Image, tuple[float, float, float, float]]:
    """Beyaz yazılı maske ve yazının 0-1 aralığındaki kutusu (sol, alt, sağ, üst)."""
    w, h = size
    m = Image.new("L", size, 0)
    d = ImageDraw.Draw(m)
    lines = wrap_for(text, w / h)
    f, b, px = fit(d, lines, font, w * fill, h * fill)
    x, y = (w - b[2] - b[0]) / 2, (h - b[3] - b[1]) / 2
    d.multiline_text((x, y), "\n".join(lines), font=f, fill=255, align="center", spacing=px // 5)
    return m, ((x + b[0]) / w, 1 - (y + b[3]) / h, (x + b[2]) / w, 1 - (y + b[1]) / h)


def lum(h: str) -> float:
    return sum(int(h[i : i + 2], 16) * k for i, k in ((1, 0.299), (3, 0.587), (5, 0.114))) / 255


def contrast(rng: random.Random, bg: float, names: list[str] | None = None, least: float = 0.38) -> str:
    """Zeminin parlaklığından (0-1) yeterince ayrılan bir renk adı."""
    ok = [n for n in names or RENK if abs(lum(RENK[n]) - bg) > least]
    return rng.choice(ok or ["beyaz" if bg < 0.5 else "siyah"])


def poster(rng: random.Random, mask: Image.Image, bg: str, fg: str, ornament: bool = True) -> tuple[Image.Image, str]:
    """Zemin + sade geometrik süs + yazı, ve açıklamadaki renk adı. Başka yazı konmaz: açıklama görseldeki her harfi söylemeli."""
    w, h = mask.size
    im = Image.new("RGB", mask.size, RENK[bg])
    d, name = ImageDraw.Draw(im), bg
    if ornament:
        near = [c for c in RENK if 0.08 < abs(lum(RENK[c]) - lum(RENK[bg])) < 0.3 and abs(lum(RENK[c]) - lum(RENK[fg])) > 0.35] or [bg]
        other, kind = rng.choice(near), rng.randrange(6)
        a = RENK[other]
        if kind < 5 and other != bg:
            name = f"{bg}-{other}"
        if kind == 0:
            r = rng.uniform(0.25, 0.42) * min(w, h)
            d.ellipse([w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r], fill=a)
        elif kind == 1:
            n = rng.randint(5, 11)
            for i in range(0, n, 2):
                d.rectangle([0, h * i / n, w, h * (i + 1) / n], fill=a)
        elif kind == 2:
            for i in range(0, 36, 2):
                p = [(w / 2 + 2 * w * math.cos(math.radians(x * 10)), h / 2 + 2 * h * math.sin(math.radians(x * 10))) for x in (i, i + 1)]
                d.polygon([(w / 2, h / 2), *p], fill=a)
        elif kind == 3:
            for k in range(4):
                y0, ph = h * (0.76 + 0.07 * k), rng.uniform(0, 6)
                c = a if k % 2 == 0 else RENK[bg]
                d.polygon([(x, y0 + 0.03 * h * math.sin(x / w * 7 + ph)) for x in range(0, w + 8, 8)] + [(w, h), (0, h)], fill=c)
        elif kind == 4:
            d.rectangle([0, 0, w, h * rng.uniform(0.12, 0.2)], fill=a)
            d.rectangle([0, h * rng.uniform(0.8, 0.88), w, h], fill=a)
    if rng.random() < 0.6:
        k, t = int(min(w, h) * rng.uniform(0.03, 0.06)), max(3, int(min(w, h) * rng.uniform(0.004, 0.012)))
        d.rectangle([k, k, w - k, h - k], outline=RENK[fg], width=t)
    im.paste(Image.new("RGB", mask.size, RENK[fg]), mask=mask)
    return im, name


def captions(rng: random.Random, t: str, s: dict) -> list[str]:
    """Üç boyda açıklama; ilki en ayrıntılısı. `s`: ne ("ahşap bir tabela"), ad ("ahşap tabela"), yer, harf, isik, aci.

    `ne` yoksa nesne yazının kendisidir (neon, kutu harf).
    """
    ad, ne, yer, harf, isik = s["ad"], s.get("ne"), capital(s["yer"]), s["harf"], s["isik"]
    son = capital(isik) + (", " + s["aci"] if s["aci"] else "") + "."
    if not ne:
        return [f'{yer} {harf} "{t}" yazısı. {son}', f'{yer} "{t}" yazan {ad}, {isik}.', rng.choice([f'"{t}" yazan {ad}', f'{capital(ad)}: "{t}"'])]
    mid = rng.choice([f'{capital(ne)}, üstünde "{t}" yazıyor, {isik}.', f'{yer} {ne}. Üzerinde {harf} "{t}" yazıyor.'])
    short = rng.choice([f'"{t}" yazan {ad}', f'{capital(ad)}, üzerinde "{t}" yazısı', f'Üstünde "{t}" yazılı {ad}'])
    return [f'{yer} {ne}, üzerinde {harf} "{t}" yazısı. {son}', mid, short]


# --- Blender ---------------------------------------------------------------------------------------------------------


def lin(h: str) -> tuple[float, float, float, float]:
    c = [int(h[i : i + 2], 16) / 255 for i in (1, 3, 5)]
    return (*(((x + 0.055) / 1.055) ** 2.4 if x > 0.04045 else x / 12.92 for x in c), 1.0)


class Mat:
    """Principled üstüne kısa düğüm yardımcıları."""

    def __init__(self, bpy, **inputs):
        self.bpy = bpy
        self.m = bpy.data.materials.new("m")
        self.m.use_nodes = True
        self.t = self.m.node_tree
        self.b = self.t.nodes["Principled BSDF"]
        for k, v in inputs.items():
            self.b.inputs[k.replace("_", " ")].default_value = v

    def n(self, kind: str, **kw):
        x = self.t.nodes.new(kind)
        for a, v in kw.items():
            setattr(x, a, v)
        return x

    def link(self, a, b) -> None:
        self.t.links.new(a, b)

    def math(self, op: str, a, b):
        x = self.n("ShaderNodeMath", operation=op, use_clamp=True)
        for i, v in enumerate((a, b)):
            if isinstance(v, (int, float)):
                x.inputs[i].default_value = v
            else:
                self.link(v, x.inputs[i])
        return x.outputs[0]

    def mix(self, f, a, b, blend: str = "MIX"):
        x = self.n("ShaderNodeMix", data_type="RGBA", blend_type=blend)
        for i, v in ((0, f), (6, a), (7, b)):
            if isinstance(v, (tuple, int, float)):
                x.inputs[i].default_value = v
            else:
                self.link(v, x.inputs[i])
        return x.outputs[2]

    def image(self, path: Path | str, uv: str, cs: str, ext: str = "REPEAT", scale: float = 1.0, shift=(0.0, 0.0), turn: float = 0.0):
        x = self.n("ShaderNodeTexImage", extension=ext)
        x.image = self.bpy.data.images.load(str(path), check_existing=True)
        x.image.colorspace_settings.name = cs
        u, mp = self.n("ShaderNodeUVMap", uv_map=uv), self.n("ShaderNodeMapping")
        mp.inputs["Scale"].default_value = (scale, scale, 1)
        mp.inputs["Location"].default_value = (*shift, 0)
        mp.inputs["Rotation"].default_value = (0, 0, turn)
        self.link(u.outputs[0], mp.inputs[0])
        self.link(mp.outputs[0], x.inputs[0])
        return x

    def noise(self, scale: float, lo: float, hi: float):
        """Nesne uzayında 0-1 arasına gerilmiş gürültü."""
        c, x, r = self.n("ShaderNodeTexCoord"), self.n("ShaderNodeTexNoise"), self.n("ShaderNodeMapRange")
        x.inputs["Scale"].default_value, x.inputs["Detail"].default_value = scale, 6
        r.inputs[1].default_value, r.inputs[2].default_value = lo, hi
        self.link(c.outputs["Object"], x.inputs["Vector"])
        self.link(x.outputs[0], r.inputs[0])
        return r.outputs[0]


class Scene:
    """Bir sahne: nesneler, ışık, kamera, çizim. Ölçüler metre; duvar y=0'da, kamera eksi y tarafında."""

    def __init__(self, bpy, assets: Path, tmp: Path, rng: random.Random):
        self.bpy, self.dir, self.tmp, self.rng = bpy, assets, tmp, rng
        self.meta = json.loads((assets / "liste.json").read_text(encoding="utf-8"))
        for o in list(bpy.data.objects):
            bpy.data.objects.remove(o, do_unlink=True)
        for block in (bpy.data.meshes, bpy.data.curves, bpy.data.materials, bpy.data.images, bpy.data.lights, bpy.data.cameras, bpy.data.worlds):
            for x in list(block):
                block.remove(x)
        self.pts: list[tuple[float, float, float]] = []  # yazının dünya köşeleri
        self.target = 0.24  # sahnenin ortalama parlaklığı (pozlama buna göre bulunur)
        self.glow: tuple[Mat, float] | None = None  # parlayan malzeme ve görüntüdeki parlaklığı

    # malzeme
    def pbr(self, tex: str, tint: str | None = None, uv: str = "m", turn: float = 0.0, rough: float = 0.0, bump: float = 1.0) -> Mat:
        """Fiziksel boyunda doku; `tint` boyanmış yüzey."""
        if tex == "mermer":
            return self.marble()
        r, s = self.rng, 1 / self.meta["doku"][tex]
        m, kw = Mat(self.bpy), {"scale": s, "shift": (r.random(), r.random()), "turn": turn}
        col = m.image(self.dir / f"{tex}_diff.jpg", uv, "sRGB", **kw).outputs[0]
        if tint:
            bw = m.n("ShaderNodeRGBToBW")
            m.link(col, bw.inputs[0])
            g = m.math("MULTIPLY", bw.outputs[0], 0.8 / max(0.02, mean_lum(self, tex) ** 2.2))
            col = m.mix(0.94, col, m.mix(0.6, lin(RENK[tint]), g, "MULTIPLY"))
        m.col = col
        m.link(col, m.b.inputs["Base Color"])
        ro = m.image(self.dir / f"{tex}_rough.jpg", uv, "Non-Color", **kw).outputs[0]
        m.link(m.math("ADD", ro, rough), m.b.inputs["Roughness"])
        nm = m.n("ShaderNodeNormalMap", uv_map=uv)
        nm.inputs["Strength"].default_value = bump
        m.link(m.image(self.dir / f"{tex}_nor.jpg", uv, "Non-Color", **kw).outputs[0], nm.inputs["Color"])
        m.link(nm.outputs[0], m.b.inputs["Normal"])
        return m

    def marble(self) -> Mat:
        """Damarlı mermer: hazır dokuların hepsi karo, derz çizgisi yazıyı bölüyor."""
        r = self.rng
        self.marble_name = r.choice(sorted(MERMER))
        base, vein = MERMER[self.marble_name]
        m = Mat(self.bpy, Roughness=r.uniform(0.08, 0.35), Coat_Weight=0.3)
        c, x = m.n("ShaderNodeTexCoord"), m.n("ShaderNodeTexNoise", noise_type="RIDGED_MULTIFRACTAL")
        x.inputs["Scale"].default_value, x.inputs["Detail"].default_value = r.uniform(1.5, 4), 8
        x.inputs["Distortion"].default_value = r.uniform(0.6, 1.6)
        off = m.n("ShaderNodeMapping")
        off.inputs["Location"].default_value = tuple(r.uniform(-9, 9) for _ in range(3))
        m.link(c.outputs["Object"], off.inputs[0])
        m.link(off.outputs[0], x.inputs["Vector"])
        e = m.n("ShaderNodeMapRange")
        e.inputs[1].default_value, e.inputs[2].default_value, e.inputs[4].default_value = 0.72, 1.25, r.uniform(0.35, 0.8)
        m.link(x.outputs[0], e.inputs[0])
        m.col = m.mix(e.outputs[0], lin(base), lin(vein))
        m.link(m.col, m.b.inputs["Base Color"])
        return m

    def printed(
        self, m: Mat, mask: Image.Image, color: tuple, wear: float = 0.0, metallic: float = 0.0, rough: float | None = None, depth: float = 0.0
    ) -> Mat:
        """Malzemenin üstüne "yazi" UV'siyle baskı; `depth` < 0 oyma, > 0 kabartma (m)."""
        f = self.tmp / f"maske{len(self.bpy.data.images)}.png"
        mask.save(f)
        a = m.image(f, "yazi", "Non-Color", "CLIP").outputs[0]
        raw = a
        if wear:
            a = m.math("MULTIPLY", a, m.noise(self.rng.uniform(20, 60), 0.5 - 0.28 * (1 - wear) - 0.12, 0.5))
        base = getattr(m, "col", None) or tuple(m.b.inputs["Base Color"].default_value)
        m.col = m.mix(a, base, color)
        m.link(m.col, m.b.inputs["Base Color"])
        if metallic:
            m.link(m.math("MULTIPLY", a, metallic), m.b.inputs["Metallic"])
        if rough is not None:
            old = m.b.inputs["Roughness"]
            prev = old.links[0].from_socket if old.links else old.default_value
            x = m.n("ShaderNodeMix")
            for i, v in ((0, a), (2, prev), (3, rough)):
                if isinstance(v, (int, float)):
                    x.inputs[i].default_value = v
                else:
                    m.link(v, x.inputs[i])
            m.link(x.outputs[0], old)
        if depth:
            b = m.n("ShaderNodeBump", invert=depth < 0)
            b.inputs["Strength"].default_value, b.inputs["Distance"].default_value = 1.0, abs(depth)
            m.link(raw, b.inputs["Height"])
            n = m.b.inputs["Normal"]
            if n.links:
                m.link(n.links[0].from_socket, b.inputs["Normal"])
            m.link(b.outputs[0], n)
        return m

    # geometri
    def mesh(self, verts, faces, uv: Callable, mat: Mat, smooth: bool = False, print_uv: Callable | None = None):
        """`uv(v, yüz)` metre cinsinden; `print_uv(v, yüz)` baskı alanında 0-1, dışında 0-1 dışı."""
        me = self.bpy.data.meshes.new("o")
        me.from_pydata(verts, [], faces)
        for name, fn in (("m", uv), ("yazi", print_uv or (lambda v, f: (-9.0, -9.0)))):
            layer = me.uv_layers.new(name=name)
            for p in me.polygons:
                for li, vi in zip(p.loop_indices, p.vertices, strict=True):
                    layer.data[li].uv = fn(verts[vi], p.index)
        me.materials.append(mat.m)
        if smooth:
            me.shade_smooth()
        o = self.bpy.data.objects.new("o", me)
        self.bpy.context.collection.objects.link(o)
        return o

    def wall(self, kind: str | None = None) -> str:
        """Kameraya bakan 14x14 m duvar; açıklamadaki adını döndürür."""
        kind = kind or self.rng.choice(sorted(DUVAR))
        self.wall_tex = self.rng.choice(DUVAR[kind])
        m = self.pbr(self.wall_tex)
        s = 7.0
        self.mesh([(-s, 0, -s), (s, 0, -s), (s, 0, s), (-s, 0, s)], [(0, 1, 2, 3)], lambda v, f: (v[0], v[2]), m)
        return f"{kind} duvar"

    def table(self) -> str:
        kind = self.rng.choice(sorted(MASA))
        m = self.pbr(self.rng.choice(MASA[kind]), turn=self.rng.choice([0, math.pi / 2]))
        w, d = 1.1, 0.75
        self.box(2 * w, 0.04, 2 * d, m, at=(0, 0, -0.02), flat=True, bevel=0.004)
        return kind

    def box(self, w: float, d: float, h: float, m: Mat, at=(0.0, 0.0, 0.0), bevel: float = 0.003, prints: bool = False, flat: bool = False):
        """Pahlı kutu. `flat`: h derinliktir ve üst yüz öne geçer (masadaki kitap gibi yatık). Ön (ya da üst) yüz baskı alanıdır."""
        x, y, z = (w / 2, h / 2, d / 2) if flat else (w / 2, d / 2, h / 2)
        v = [(sx * x, sy * y, sz * z) for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)]
        faces = [(0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5), (4, 5, 7, 6), (0, 2, 3, 1)]  # ön, arka, sol, sağ, üst, alt
        face = 4 if flat else 0

        def uv(p, f):
            return ((p[0], p[2]), (p[0], p[2]), (p[1], p[2]), (p[1], p[2]), (p[0], p[1]), (p[0], p[1]))[f]

        def puv(p, f):
            if f != face:
                return (-9.0, -9.0)
            return (p[0] / w + 0.5, (p[1] if flat else p[2]) / h + 0.5)

        o = self.mesh(v, faces, uv, m, print_uv=puv if prints else None)
        o.location = at
        b = o.modifiers.new("pah", "BEVEL")
        b.width, b.segments, b.limit_method = bevel, 3, "NONE"
        return o

    def lathe(self, profile: list[tuple[float, float]], m: Mat, prints: tuple[float, float, float] | None = None, at=(0.0, 0.0, 0.0), n: int = 96):
        """(yarıçap, z) çizgisini döndürür. `prints`: baskının yarım açısı (rad) ve z aralığı; ön yüz eksi y."""
        v = [(r * math.sin(2 * math.pi * i / n), -r * math.cos(2 * math.pi * i / n), z) for r, z in profile for i in range(n)]
        faces = [(j * n + i, j * n + (i + 1) % n, (j + 1) * n + (i + 1) % n, (j + 1) * n + i) for j in range(len(profile) - 1) for i in range(n)]
        rmax = max(r for r, _ in profile)

        def ang(p, f):
            a = math.atan2(p[0], -p[1])
            i = f % n
            return a - 2 * math.pi if i >= n / 2 and a > 0 else a + 2 * math.pi if i < n / 2 and a < 0 else a

        def puv(p, f):
            q, z0, z1 = prints
            j = f // n
            if min(profile[j][0], profile[j + 1][0]) < rmax * 0.97:
                return (-9.0, -9.0)
            return (ang(p, f) / (2 * q) + 0.5, (p[2] - z0) / (z1 - z0))

        o = self.mesh(v, faces, lambda p, f: (ang(p, f) * rmax, p[2]), m, True, puv if prints else None)
        o.location = at
        return o

    def text3d(self, text: str, font: str, w: float, h: float, m: Mat, at, extrude: float, bevel: float, lying: bool = False):
        """Gerçek harf geometrisi; köşeleri `pts`e yazar. Çizgiler yazı tipinden değil maskeden izlenir: bitişik el yazısında üst üste
        binen harfler delik açıyordu."""
        import numpy as np
        from contourpy import contour_generator

        px = 2600 / w
        mask, (x0, y0, x1, y1) = stamp(text, font, (2600, max(200, int(h * px))), 0.97)
        g = np.asarray(mask.filter(ImageFilter.GaussianBlur(1.3)), dtype=np.float32)
        cu = self.bpy.data.curves.new("yazi", "CURVE")
        cu.dimensions, cu.fill_mode, cu.extrude, cu.bevel_depth, cu.bevel_resolution = "2D", "BOTH", extrude, bevel, 3
        for c in contour_generator(z=g).lines(127.0):
            c = c[:-1][:: 2 if len(c) > 60 else 1]
            if len(c) < 8:
                continue
            sp = cu.splines.new("POLY")
            sp.points.add(len(c) - 1)
            xy = np.zeros((len(c), 4), dtype=np.float32)
            xy[:, 0], xy[:, 1], xy[:, 3] = (c[:, 0] - g.shape[1] / 2) / px, (g.shape[0] / 2 - c[:, 1]) / px, 1
            sp.points.foreach_set("co", xy.ravel())
            sp.use_cyclic_u = True
        cu.materials.append(m.m)
        o = self.bpy.data.objects.new("yazi", cu)
        self.bpy.context.collection.objects.link(o)
        x, y, z = at
        top = extrude + bevel
        if lying:
            o.location = (x, y, z + top)
        else:
            o.rotation_euler, o.location = (math.pi / 2, 0, 0), (x, y - top, z)
        for u in (x0, x1):
            for v in (y0, y1):
                p, q = (u - 0.5) * w, (v - 0.5) * h
                self.pts.append((x + p, y + q, z + 2 * top) if lying else (x + p, y - 2 * top, z + q))
        return o

    def plate_pts(self, box01, w: float, h: float, at=(0.0, 0.0, 0.0), lying: bool = False, rot: float = 0.0) -> None:
        """Baskı maskesindeki yazı kutusunun dünyadaki köşeleri."""
        x0, y0, x1, y1 = box01
        for u in (x0, x1):
            for v in (y0, y1):
                p, q = (u - 0.5) * w, (v - 0.5) * h
                if lying:
                    self.pts.append((at[0] + p * math.cos(rot) - q * math.sin(rot), at[1] + p * math.sin(rot) + q * math.cos(rot), at[2]))
                else:
                    self.pts.append((at[0] + p, at[1], at[2] + q))

    # ışık ve kamera
    def world(self, tags: list[str], strength: float = 1.0) -> str:
        r = self.rng
        h = r.choice(sorted(k for k, t in self.meta["isik"].items() if t in tags))
        w = self.bpy.data.worlds.new("w")
        self.bpy.context.scene.world = w
        w.use_nodes = True
        t = w.node_tree
        e, mp, c = t.nodes.new("ShaderNodeTexEnvironment"), t.nodes.new("ShaderNodeMapping"), t.nodes.new("ShaderNodeTexCoord")
        e.image = self.bpy.data.images.load(str(self.dir / f"{h}.hdr"))
        mp.inputs["Rotation"].default_value = (0, 0, r.uniform(0, 2 * math.pi))
        t.links.new(c.outputs["Generated"], mp.inputs[0])
        t.links.new(mp.outputs[0], e.inputs[0])
        bg = next(n for n in t.nodes if n.type == "BACKGROUND")
        t.links.new(e.outputs[0], bg.inputs[0])
        bg.inputs[1].default_value = strength
        if self.meta["isik"][h] == "night" and strength == 1.0:
            self.target = 0.09
        return r.choice(ISIK[self.meta["isik"][h]])

    def camera(self, size: tuple[int, int], yaw: float, pitch: float, fill: float, lens: float, fstop: float) -> None:
        """`pts` kadrajın `fill` kadarını kaplayacak uzaklığa kamera koyar."""
        from mathutils import Matrix, Vector

        bpy, r = self.bpy, self.rng
        c = sum((Vector(p) for p in self.pts), Vector()) / len(self.pts)
        d = Vector((math.sin(yaw) * math.cos(pitch), -math.cos(yaw) * math.cos(pitch), math.sin(pitch)))
        zc = d.normalized()
        xc = (Vector((0, 0, 1)).cross(zc) if abs(zc.z) < 0.99 else Vector((1, 0, 0))).normalized()
        xc = Matrix.Rotation(math.radians(r.uniform(-3, 3)), 3, zc) @ xc
        yc = zc.cross(xc)
        w, h = size
        half = 18 / lens
        tx, ty = half * min(1, w / h), half * min(1, h / w)

        def extent(dist: float) -> float:
            e = 0.0
            for p in self.pts:
                q = Vector(p) - (c + zc * dist)
                e = max(e, abs(q.dot(xc)) / (-q.dot(zc)) / tx, abs(q.dot(yc)) / (-q.dot(zc)) / ty) if q.dot(zc) < 0 else 99.0
            return e

        lo, hi = 0.02, 60.0
        for _ in range(50):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if extent(mid) > fill else (lo, mid)
        cam = bpy.data.cameras.new("k")
        o = bpy.data.objects.new("k", cam)
        bpy.context.collection.objects.link(o)
        o.matrix_world = Matrix.Translation(c + zc * hi) @ Matrix((xc, yc, zc)).transposed().to_4x4()
        cam.lens, cam.sensor_width, cam.clip_start = lens, 36, 0.01
        room = (1 - extent(hi)) * 0.5 * 0.75  # yazı kadrajdan çıkmadan kompozisyonu kaydır
        cam.shift_x, cam.shift_y = r.uniform(-room, room) * min(1, w / h), r.uniform(-room, room) * min(1, h / w)
        cam.dof.use_dof, cam.dof.focus_distance, cam.dof.aperture_fstop = True, hi, fstop
        s = bpy.context.scene
        s.camera, s.render.resolution_x, s.render.resolution_y = o, w, h

    def shoot(self, out: Path, spp: int) -> None:
        """Önce küçük ve hızlı bir çekimle pozlama bulunur, sonra asıl görüntü."""
        import numpy as np

        s = self.bpy.context.scene
        s.render.engine, s.cycles.use_adaptive_sampling, s.cycles.max_bounces = "CYCLES", True, 8
        s.view_settings.view_transform = "AgX"
        s.view_settings.look = self.rng.choice(["AgX - Medium High Contrast", "AgX - High Contrast", "AgX - Punchy"])
        im = s.render.image_settings
        s.render.resolution_percentage, s.cycles.samples, s.cycles.use_denoising, im.file_format = 8, 12, False, "OPEN_EXR"
        s.render.filepath = str(self.tmp / "olcu.exr")
        self.bpy.ops.render.render(write_still=True)
        i = self.bpy.data.images.load(s.render.filepath)
        i.colorspace_settings.name = "Non-Color"
        a = np.array(i.pixels[:], dtype=np.float32).reshape(-1, 4)[:, :3] @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
        self.bpy.data.images.remove(i)
        ev = math.log2(self.target / math.exp(float(np.log(np.maximum(a, 1e-5)).mean())))
        if self.target > 0.2:  # gündüz: beyazı çok olan sahne gri kalmasın, en parlak yerler de hesaba katılır
            ev = (ev + math.log2(1.1 / max(1e-4, float(np.percentile(a, 95))))) / 2
        s.view_settings.exposure = ev = ev + self.rng.uniform(-0.35, 0.35)
        if self.glow:
            self.glow[0].b.inputs["Emission Strength"].default_value = self.glow[1] / 2**ev
        s.render.resolution_percentage, s.cycles.samples, s.cycles.use_denoising, im.file_format = 100, spp, True, "PNG"
        s.render.filepath = str(out)
        self.bpy.ops.render.render(write_still=True)


# --- Sahneler --------------------------------------------------------------------------------------------------------


def shape(rng: random.Random, t: str, lo: float, hi: float) -> float:
    """Yazının doğal en-boy oranı, aralığa kırpılmış."""
    ls = wrap_for(t, rng.uniform(lo, hi))
    return min(hi, max(lo, max(map(len, ls)) * 0.55 / (len(ls) * 1.2)))


def mean_lum(s: Scene, tex: str) -> float:
    if tex == "mermer":
        return lum(MERMER[s.marble_name][0])
    r, g, b = Image.open(s.dir / f"{tex}_diff.jpg").resize((1, 1), Image.Resampling.BOX).getpixel((0, 0))
    return (0.299 * r + 0.587 * g + 0.114 * b) / 255


def day(rng: random.Random) -> list[str]:
    return rng.choice([["clear"], ["clear", "partly cloudy"], ["overcast"], ["sunrise-sunset"], ["sunrise-sunset", "clear"], ["night"]])


def ahsap_tabela(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    yer = s.wall(r.choice(["tuğla", "sıvalı", "taş", "ahşap"]))
    a = shape(r, t, 1.6, 5)
    w = r.uniform(0.8, 1.5)
    h, tex = w / a * 1.15, r.choice(LEVHA)
    tint = r.choice([None, None, "beyaz", "yeşil", "lacivert", "siyah", "krem", "turkuaz", "bordo"])
    bg = lum(RENK[tint]) if tint else mean_lum(s, tex)
    renk, style = contrast(r, bg, ["beyaz", "siyah", "sarı", "krem", "kırmızı", "lacivert", "yeşil"]), r.choice(["kabartma", "kabartma", "boya", "oyma"])
    y = -0.03 - r.uniform(0, 0.02)
    if style == "kabartma":
        k = r.randint(1, 3)
        for i in range(k):
            s.box(w, 0.03, h / k - 0.003, s.pbr(tex, tint), at=(0, y, (i + 0.5) * h / k - h / 2), bevel=0.004)
        m = Mat(s.bpy, Base_Color=lin(RENK[renk]), Roughness=r.uniform(0.25, 0.6))
        if r.random() < 0.2:
            renk, m = "altın rengi", Mat(s.bpy, Base_Color=(0.83, 0.55, 0.2, 1), Metallic=1.0, Roughness=0.28)
        s.text3d(t, font, w * 0.84, h * 0.72, m, (0, y - 0.015, 0), r.uniform(0.004, 0.012), 0.0015)
        harf = f"{renk} kabartma harflerle"
    else:
        mask, b = stamp(t, font, (2048, int(2048 * h / w)))
        m = s.pbr(tex, tint)
        if style == "oyma":
            renk = "siyah" if bg > 0.35 else "krem"
            s.printed(m, mask, lin(RENK[renk]), depth=-0.004, rough=0.8)
        else:
            s.printed(m, mask, lin(RENK[renk]), wear=r.uniform(0, 0.8), rough=0.55)
        s.box(w, 0.03, h, m, at=(0, y, 0), bevel=0.004, prints=True)
        s.plate_pts(b, w, h, (0, y - 0.015, 0))
        harf = "oyma harflerle" if style == "oyma" else f"{renk} boyayla"
    ad = f"{tint} boyalı ahşap tabela" if tint else "ahşap tabela"
    return {"ad": ad, "ne": ad.replace(" tabela", " bir tabela"), "yer": f"{yer}da asılı", "harf": harf, "isik": s.world(day(r))}


def kutu_harf(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    kind = r.choice(["tuğla", "sıvalı", "beton", "taş", "ahşap"])
    yer = s.wall(kind)
    renk = contrast(r, mean_lum(s, s.wall_tex), ["beyaz", "siyah", "kırmızı", "sarı", "lacivert", "yeşil", "krem", "bordo"], 0.48)
    w = r.uniform(1.6, 3.0)
    e = r.uniform(0.015, 0.035)
    s.text3d(t, font, w, w / shape(r, t, 1.5, 5), Mat(s.bpy, Base_Color=lin(RENK[renk]), Roughness=r.uniform(0.2, 0.5)), (0, -0.01, 0), e, 0.002)
    return {"ad": f"{renk} kutu harfli cephe yazısı", "yer": f"{yer}da", "harf": f"üç boyutlu {renk} harflerle", "isik": s.world(day(r))}


def neon(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    yer = s.wall(r.choice(["tuğla", "tuğla", "beton", "ahşap", "sıvalı"]))
    renk = r.choice(sorted(NEON))
    w = r.uniform(0.8, 1.4)
    m = Mat(s.bpy, Emission_Color=lin(NEON[renk]), Base_Color=(0, 0, 0, 1))
    s.glow = (m, r.uniform(2.5, 5))
    s.text3d(t, font, w, w / shape(r, t, 1.4, 4.5), m, (0, -r.uniform(0.03, 0.06), 0), 0, w * 0.002)
    s.world(["night", "indoor", "sunrise-sunset"], 0.3)
    s.target = r.uniform(0.03, 0.07)
    return {"ad": f"{renk} neon tabela", "yer": f"loş ışıkta {yer}da parlayan", "harf": f"{renk} neon ışıklı", "isik": "karanlık ortam", "bloom": True}


def isikli_kutu(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    yer = s.wall(r.choice(["tuğla", "sıvalı", "beton"]))
    w = r.uniform(1.0, 2.2)
    h = w / shape(r, t, 1.6, 4.5) * 1.2
    bg = r.choice(["beyaz", "sarı", "kırmızı", "lacivert", "yeşil", "turkuaz", "krem"])
    fg = "beyaz" if lum(RENK[bg]) < 0.5 else r.choice(["siyah", "lacivert", "bordo"])
    mask, b = stamp(t, font, (2048, int(2048 * h / w)), 0.84)
    f = s.tmp / "kutu.png"
    poster(r, mask, bg, fg, ornament=False)[0].save(f)
    m = Mat(s.bpy, Roughness=0.25, Base_Color=(0.02, 0.02, 0.02, 1))
    s.glow = (m, r.uniform(0.8, 1.3))
    m.link(m.image(f, "yazi", "sRGB", "CLIP").outputs[0], m.b.inputs["Emission Color"])
    s.box(w, 0.12, h, m, at=(0, -0.07, 0), bevel=0.006, prints=True)
    k = Mat(s.bpy, Base_Color=(0.35, 0.35, 0.36, 1), Metallic=1.0, Roughness=0.35)
    for x, z, ww, hh in ((0, h / 2, w + 0.03, 0.03), (0, -h / 2, w + 0.03, 0.03), (w / 2, 0, 0.03, h), (-w / 2, 0, 0.03, h)):
        s.box(ww, 0.13, hh, k, at=(x, -0.07, z))
    s.plate_pts(b, w, h, (0, -0.13, 0))
    s.world(["night", "sunrise-sunset", "overcast"], 0.3)
    s.target = r.uniform(0.05, 0.11)
    return {"ad": f"{bg} ışıklı tabela", "ne": f"{bg} ışıklı bir tabela", "yer": f"akşam {yer}da asılı", "harf": f"{fg} harflerle",
            "isik": "alacakaranlık", "bloom": True}


def levha(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    yer = s.wall(r.choice(["tuğla", "sıvalı", "taş", "beton"]))
    w = r.uniform(0.45, 0.8)
    h = w / shape(r, t, 1.6, 4) * 1.1
    bg = r.choice(["lacivert", "lacivert", "yeşil", "kırmızı", "beyaz", "siyah", "kahverengi"])
    fg = "beyaz" if bg != "beyaz" else r.choice(["lacivert", "kırmızı", "siyah"])
    mask, b = stamp(t, font, (2048, int(2048 * h / w)), 0.78)
    d, k = ImageDraw.Draw(mask), int(0.035 * mask.height + 12)
    d.rounded_rectangle([k, k, 2048 - k, mask.height - k], radius=k * 2, outline=255, width=max(8, k // 3))
    m = s.printed(Mat(s.bpy, Base_Color=lin(RENK[bg]), Roughness=r.uniform(0.12, 0.4)), mask, lin(RENK[fg]), wear=r.uniform(0, 0.35))
    s.box(w, 0.006, h, m, at=(0, -0.012, 0), bevel=0.002, prints=True)
    vida = Mat(s.bpy, Base_Color=(0.5, 0.5, 0.5, 1), Metallic=1.0, Roughness=0.4)
    for x in (-1, 1):
        o = s.lathe([(0.0001, 0.004), (0.004, 0.003), (0.006, 0)], vida, n=24)
        o.rotation_euler, o.location = (math.pi / 2, 0, 0), (x * (w / 2 - 0.02), -0.015, 0)
    s.plate_pts(b, w, h, (0, -0.015, 0))
    ad = f"{bg} emaye levha"
    return {"ad": ad, "ne": f"{bg} emaye bir levha", "yer": f"{yer}da asılı", "harf": f"{fg} harflerle", "isik": s.world(day(r))}


def sheet(s: Scene, w: float, h: float, m: Mat, y: Callable[[float, float], float], n: int = 60):
    v = [((i / n - 0.5) * w, y(i / n, j / n), (j / n - 0.5) * h) for j in range(n + 1) for i in range(n + 1)]
    k = n + 1
    f = [(j * k + i, j * k + i + 1, (j + 1) * k + i + 1, (j + 1) * k + i) for j in range(n) for i in range(n)]
    return s.mesh(v, f, lambda p, q: (p[0], p[2]), m, True, lambda p, q: (p[0] / w + 0.5, p[2] / h + 0.5))


def afis(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    yer = s.wall()
    w = r.uniform(0.45, 0.8)
    h = w * r.choice([1.41, 1.41, 1.5, 1.0, 0.71])
    bg = r.choice(sorted(RENK))
    fg = contrast(r, lum(RENK[bg]))
    mask, b = stamp(t, font, (1448, int(1448 * h / w)), r.uniform(0.66, 0.84))
    f = s.tmp / "afis.png"
    im, ad = poster(r, mask, bg, fg)
    im.save(f)
    m = Mat(s.bpy, Roughness=r.uniform(0.35, 0.8))
    m.link(m.image(f, "yazi", "sRGB", "EXTEND").outputs[0], m.b.inputs["Base Color"])
    p, q, c = r.uniform(0, 6), r.uniform(0, 6), r.uniform(0.001, 0.006)
    framed = r.random() < 0.4
    sheet(s, w, h, m, lambda u, v: -0.012 - (0 if framed else c * (1 + math.sin(5 * u + p) * math.sin(4 * v + q))))
    if framed:
        k = s.pbr(r.choice(LEVHA)) if r.random() < 0.5 else Mat(s.bpy, Base_Color=lin(RENK["siyah"]), Roughness=0.3)
        for x, z, ww, hh in ((0, h / 2, w + 0.04, 0.025), (0, -h / 2, w + 0.04, 0.025), (w / 2, 0, 0.025, h), (-w / 2, 0, 0.025, h)):
            s.box(ww, 0.03, hh, k, at=(x, -0.015, z))
    s.plate_pts(b, w, h, (0, -0.014, 0))
    ad = f"{'çerçeveli ' if framed else ''}{ad} afiş"
    isik = s.world(r.choice([["indoor"], ["studio"], *[day(r)] * 2]))
    return {"ad": ad, "ne": ad.replace(" afiş", " bir afiş"), "yer": f"{yer}da asılı", "harf": f"{fg} harflerle", "isik": isik}


def kitap(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    yer = s.table()
    w, h, d, rot = r.uniform(0.13, 0.17), r.uniform(0.2, 0.24), r.uniform(0.018, 0.04), math.radians(r.uniform(-22, 22))
    mask, b = stamp(t, font, (1400, int(1400 * h / w)), r.uniform(0.66, 0.82))
    bg = r.choice(["bordo", "lacivert", "yeşil", "siyah", "krem", "kırmızı", "turkuaz", "mor", "gri", "kahverengi", "sarı"])
    if r.random() < 0.55:
        gold = lum(RENK[bg]) < 0.36
        m = s.pbr(r.choice(["rough_linen", "stretch_poplin", "cotton_jersey"]), bg, rough=0.1)
        s.printed(m, mask, (0.9, 0.62, 0.22, 1) if gold else lin(RENK["siyah"]), metallic=0.35 if gold else 0.0, rough=0.35 if gold else 0.6)
        ad, harf = f"{bg} bez ciltli kitap", "yaldızlı harflerle" if gold else "siyah harflerle"
    else:
        fg = contrast(r, lum(RENK[bg]))
        f = s.tmp / "kapak.png"
        im, ad = poster(r, mask, bg, fg)
        im.save(f)
        m = Mat(s.bpy, Roughness=r.uniform(0.25, 0.5), Base_Color=lin(RENK[bg]))
        x = m.image(f, "yazi", "sRGB", "CLIP")
        m.link(m.mix(x.outputs[1], lin(RENK[bg]), x.outputs[0]), m.b.inputs["Base Color"])
        ad, harf = f"{ad} kapaklı kitap", f"{fg} harflerle"
    side = Mat(s.bpy, Base_Color=lin(RENK[bg]), Roughness=0.7)
    page = Mat(s.bpy, Base_Color=(0.78, 0.72, 0.6, 1), Roughness=0.9)
    parts = [s.box(w, 0.003, h, m, at=(0, 0, d + 0.0015), bevel=0.0012, prints=True, flat=True),
             s.box(w, 0.003, h, side, at=(0, 0, 0.0015), bevel=0.0012, flat=True),
             s.box(w - 0.006, d - 0.003, h - 0.008, page, at=(0, 0, d / 2 + 0.0015), bevel=0.001, flat=True),
             s.box(0.003, d + 0.003, h, side, at=(-w / 2 + 0.0015, 0, d / 2 + 0.0015), bevel=0.0012, flat=True)]
    for o in parts:
        x, y = o.location.x, o.location.y
        o.rotation_euler, o.location = (0, 0, rot), (x * math.cos(rot) - y * math.sin(rot), x * math.sin(rot) + y * math.cos(rot), o.location.z)
    s.plate_pts(b, w, h, (0, 0, d + 0.003), lying=True, rot=rot)
    isik = s.world(r.choice([["indoor"], ["studio"], ["clear", "partly cloudy"], ["sunrise-sunset"]]))
    return {"ad": ad, "ne": ad.replace(" kitap", " bir kitap"), "yer": f"{yer} üzerinde duran", "harf": harf, "isik": isik, "masa": "üst"}


def curved_pts(s: Scene, b, q: float, rad: float, z0: float, z1: float) -> None:
    for u in (b[0], (b[0] + b[2]) / 2, b[2]):
        a = (u - 0.5) * 2 * q
        s.pts += [(rad * math.sin(a), -rad * math.cos(a), z0 + v * (z1 - z0)) for v in (b[1], b[3])]


def kupa(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    yer = s.table()
    bg = r.choice(["beyaz", "beyaz", "krem", "siyah", "lacivert", "kırmızı", "turkuaz", "sarı", "yeşil", "gri"])
    fg = contrast(r, lum(RENK[bg]))
    R, H, q = 0.041, r.uniform(0.09, 0.105), 0.78
    z0, z1 = 0.014, H - 0.014
    mask, b = stamp(t, font, (1400, int(1400 * (z1 - z0) / (2 * q * R))), 0.86)
    m = s.printed(Mat(s.bpy, Base_Color=lin(RENK[bg]), Roughness=r.uniform(0.08, 0.3), Coat_Weight=0.5), mask, lin(RENK[fg]))
    prof = [(0.0002, 0), (0.035, 0), (0.0395, 0.003), (R, 0.009), (R, H - 0.004), (R - 0.001, H - 0.001), (R - 0.002, H), (R - 0.003, H - 0.001),
            (R - 0.0035, H - 0.004), (R - 0.0037, 0.015), (0.03, 0.007), (0.0002, 0.006)]
    s.lathe(prof, m, (q, z0, z1))
    cu = s.bpy.data.curves.new("kulp", "CURVE")
    cu.dimensions, cu.bevel_depth, cu.bevel_resolution = "3D", 0.0055, 6
    sp = cu.splines.new("POLY")
    n, side = 24, r.choice([-1, 1])
    sp.points.add(n)
    for i in range(n + 1):
        a = math.pi * (i / n - 0.5)
        sp.points[i].co = (side * (R - 0.002 + 0.028 * math.cos(a)), 0, H * 0.52 + 0.029 * math.sin(a), 1)
    cu.materials.append(Mat(s.bpy, Base_Color=lin(RENK[bg]), Roughness=0.15).m)
    s.bpy.context.collection.objects.link(s.bpy.data.objects.new("kulp", cu))
    s.lathe([(0.0002, H - 0.014), (R - 0.0036, H - 0.014)], Mat(s.bpy, Base_Color=(0.045, 0.018, 0.008, 1), Roughness=0.08))
    curved_pts(s, b, q, R, z0, z1)
    isik = s.world(r.choice([["indoor"], ["studio"], ["clear", "partly cloudy"], ["sunrise-sunset"]]))
    return {"ad": f"{bg} seramik kupa", "ne": f"{bg} seramik bir kupa", "yer": f"{yer} üzerinde duran", "harf": f"{fg} harflerle", "isik": isik, "masa": "yan"}


def kavanoz(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    yer = s.table()
    ic = {"reçel": (0.28, 0.015, 0.01, 1), "bal": (0.65, 0.26, 0.02, 1), "turşu": (0.3, 0.36, 0.08, 1)}
    ne = next(k for k in ic if k in lower(t))
    R, H, q = 0.038, r.uniform(0.085, 0.12), 0.85
    jam = Mat(s.bpy, Base_Color=ic[ne], Roughness=0.12, Coat_Weight=1.0, Subsurface_Weight=0.35, Subsurface_Radius=(0.02, 0.008, 0.004))
    s.lathe([(0.0002, 0), (R - 0.004, 0), (R, 0.004), (R, H - 0.012), (R - 0.004, H - 0.004), (R - 0.006, H)], jam)
    gold, c = r.random() < 0.5, lin(RENK[r.choice(["kırmızı", "beyaz", "siyah", "yeşil"])])
    lid = Mat(s.bpy, Base_Color=(0.8, 0.55, 0.22, 1) if gold else c, Metallic=float(gold), Roughness=0.32)
    s.lathe([(R - 0.004, H - 0.002), (R - 0.001, H - 0.001), (R - 0.001, H + 0.012), (R - 0.003, H + 0.014), (0.0002, H + 0.014)], lid)
    bg = r.choice(["beyaz", "krem", "krem", "sarı", "yeşil", "bordo", "siyah"])
    fg = contrast(r, lum(RENK[bg]))
    z0, z1, rad = 0.016, H - 0.022, R + 0.0004
    mask, b = stamp(t, font, (1400, int(1400 * (z1 - z0) / (2 * q * rad))), 0.8)
    f = s.tmp / "etiket.png"
    poster(r, mask, bg, fg, ornament=False)[0].save(f)
    m = Mat(s.bpy, Roughness=0.65)
    m.link(m.image(f, "yazi", "sRGB", "EXTEND").outputs[0], m.b.inputs["Base Color"])
    n = 48
    v = [(rad * math.sin(a), -rad * math.cos(a), z) for z in (z0, z1) for a in (q * (2 * i / n - 1) for i in range(n + 1))]
    f = [(i, i + 1, n + 2 + i, n + 1 + i) for i in range(n)]
    s.mesh(v, f, lambda p, k: (0, 0), m, True, lambda p, k: (math.atan2(p[0], -p[1]) / (2 * q) + 0.5, (p[2] - z0) / (z1 - z0)))
    curved_pts(s, b, q, rad, z0, z1)
    isik = s.world(r.choice([["indoor"], ["studio"], ["clear", "partly cloudy"]]))
    harf = f"{bg} etikette {fg} harflerle"
    return {"ad": f"{ne} kavanozu", "ne": f"bir {ne} kavanozu", "yer": f"{yer} üzerinde duran", "harf": harf, "isik": isik, "masa": "yan"}


def kara_tahta(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    yer = s.wall(r.choice(["tuğla", "sıvalı", "ahşap", "beton"]))
    w = r.uniform(0.5, 0.95)
    h = w * r.choice([0.65, 0.75, 1.3, 1.45])
    bg, renk = r.choice([("#1b1c1d", "kara"), ("#1d3a2c", "yeşil")]), r.choice(["beyaz", "beyaz", "sarı", "pembe"])
    mask, b = stamp(t, font, (2000, int(2000 * h / w)), r.uniform(0.7, 0.84))
    grain = Image.effect_noise(mask.size, 90).filter(ImageFilter.GaussianBlur(1.2)).point(lambda v: 255 if v > 104 else 110)
    mask = ImageChops.multiply(mask.filter(ImageFilter.GaussianBlur(1.5)), grain)
    m = Mat(s.bpy, Roughness=0.85)
    m.col = m.mix(m.math("MULTIPLY", m.noise(4, 0.35, 0.8), 0.12), lin(bg[0]), (0.75, 0.75, 0.75, 1))
    s.printed(m, mask, lin(RENK[renk]))
    s.box(w, 0.012, h, m, at=(0, -0.012, 0), prints=True)
    k = s.pbr(r.choice(LEVHA))
    for x, z, ww, hh in ((0, h / 2, w + 0.06, 0.035), (0, -h / 2, w + 0.06, 0.035), (w / 2, 0, 0.035, h), (-w / 2, 0, 0.035, h)):
        s.box(ww, 0.03, hh, k, at=(x, -0.016, z))
    s.plate_pts(b, w, h, (0, -0.018, 0))
    isik = s.world(r.choice([["indoor"], ["overcast"], ["clear", "partly cloudy"]]))
    ad = "kara tahta" if bg[1] == "kara" else "yeşil yazı tahtası"
    return {"ad": ad, "ne": "ahşap çerçeveli bir " + ad, "yer": f"{yer}da asılı", "harf": f"{renk} tebeşirle", "isik": isik}


def kitabe(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    yer = s.wall(r.choice(["taş", "tuğla", "sıvalı"]))
    w = r.uniform(0.6, 1.1)
    h, tex = w / shape(r, t, 1.2, 3.2) * 1.25, r.choice(TAS)
    mask, b = stamp(t, font, (2048, int(2048 * h / w)), 0.78)
    m = s.pbr(tex) if tex == "mermer" else s.pbr(tex, rough=-0.15)
    renk = "siyah" if mean_lum(s, tex) > 0.4 else r.choice(["altın rengi", "beyaz"])
    gold = renk == "altın rengi"
    s.printed(m, mask, (0.8, 0.53, 0.19, 1) if gold else lin(RENK[renk]), metallic=0.35 if gold else 0.0, rough=0.4, depth=-0.005)
    s.box(w, 0.035, h, m, at=(0, -0.018, 0), bevel=0.006, prints=True)
    s.plate_pts(b, w, h, (0, -0.036, 0))
    ad = f"{s.marble_name} mermer kitabe" if tex == "mermer" else "taş kitabe"
    return {"ad": ad, "ne": ad.replace(" kitabe", " bir kitabe"), "yer": f"{yer}da", "harf": f"oyma, {renk} harflerle", "isik": s.world(day(r))}


def pankart(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    yer = s.wall(r.choice(["tuğla", "sıvalı", "taş", "beton"]))
    w = r.uniform(1.6, 2.8)
    h = w / shape(r, t, 2.4, 5) * 1.15
    bg = r.choice(["beyaz", "krem", "kırmızı", "sarı", "lacivert", "yeşil", "turkuaz"])
    fg = contrast(r, lum(RENK[bg]), ["beyaz", "siyah", "kırmızı", "lacivert", "sarı", "yeşil"])
    mask, b = stamp(t, font, (3000, int(3000 * h / w)), 0.84)
    m = s.printed(s.pbr(r.choice(KUMAS), bg, rough=0.1), mask, lin(RENK[fg]))
    a, k, p = r.uniform(0.004, 0.018), r.uniform(9, 22), r.uniform(0, 6)
    sheet(s, w, h, m, lambda u, v: -0.06 - a * math.sin(k * u + p + 1.3 * math.sin(3 * v)) * (1.15 - v) - 0.4 * a * math.sin(2.7 * k * u + p), 160)
    s.plate_pts(b, w, h, (0, -0.07, 0))
    ad = f"{bg} kumaş pankart"
    return {"ad": ad, "ne": f"{bg} kumaş bir pankart", "yer": f"{yer}ın önüne gerilmiş", "harf": f"{fg} harflerle", "isik": s.world(day(r))}


def pasta(s: Scene, t: str, font: str) -> dict:
    r = s.rng
    s.table()
    cream = {"beyaz": (0.86, 0.8, 0.7, 1), "pembe": (0.85, 0.42, 0.45, 1), "çikolatalı": (0.09, 0.035, 0.016, 1)}
    bg = r.choice(sorted(cream))
    fg = r.choice(["çikolatalı"] if bg == "beyaz" else ["beyaz"])
    if bg == "beyaz" and r.random() < 0.4:
        fg = "kırmızı"
    R, H = r.uniform(0.11, 0.14), r.uniform(0.06, 0.09)

    def krema(c):
        return Mat(s.bpy, Base_Color=c, Roughness=0.42, Subsurface_Weight=0.25, Subsurface_Radius=(0.01, 0.006, 0.004))

    tabak = [(0.0002, 0.004), (R + 0.02, 0.004), (R + 0.045, 0.012), (R + 0.047, 0.014), (R + 0.02, 0.008), (0.0002, 0.008)]
    s.lathe(tabak, Mat(s.bpy, Base_Color=(0.8, 0.8, 0.78, 1), Roughness=0.1))
    body, z = krema(cream[bg]), 0.008
    s.lathe([(0.0002, z), (R, z), (R, z + H - 0.012), (R - 0.0035, z + H - 0.0035), (R - 0.012, z + H), (0.0002, z + H)], body, n=160)
    top = krema(cream[r.choice(sorted(cream))])
    n = r.randint(30, 42)
    first = None
    for i in range(n):
        a = 2 * math.pi * i / n
        if first is None:
            k = math.pi * R / n * 0.95
            first = s.lathe([(k, 0), (k * 1.05, k * 0.4), (k * 0.75, k * 0.95), (k * 0.35, k * 1.4), (0.0002, k * 1.8)], top, n=28)
            o = first
        else:
            o = first.copy()
            s.bpy.context.collection.objects.link(o)
        o.location = ((R - k * 1.1) * math.cos(a), (R - k * 1.1) * math.sin(a), z + H)
    ink = krema(lin(RENK["kırmızı"]) if fg == "kırmızı" else cream[fg])
    s.text3d(t, font, R * 1.45, R * 1.05, ink, (0, 0, z + H), 0.0012, 0.0014, lying=True)
    isik = s.world(r.choice([["indoor"], ["studio"], ["clear", "partly cloudy"]]))
    ad = f"{bg} kremalı pasta" if bg != "çikolatalı" else "çikolatalı pasta"
    harf = "çikolatayla yazılmış" if fg == "çikolatalı" else f"{fg} kremayla yazılmış"
    return {"ad": ad, "ne": ad.replace(" pasta", " bir pasta"), "yer": "masada duran", "harf": harf, "isik": isik, "masa": "pasta"}


SAHNELER: dict[str, tuple[Callable, list[str], float]] = {  # işlev, yazı türleri, pay
    "tabela": (ahsap_tabela, ["dükkân", "dükkân", "sokak", "duyuru"], 3), "kutu_harf": (kutu_harf, ["dükkân", "kitabe"], 1.5),
    "neon": (neon, ["slogan", "dükkân"], 1.5), "isikli_kutu": (isikli_kutu, ["dükkân", "duyuru"], 1.5), "levha": (levha, ["sokak", "duyuru"], 2),
    "afis": (afis, ["etkinlik", "slogan", "atasözü", "duyuru"], 3), "kitap": (kitap, ["kitap"], 2), "kupa": (kupa, ["slogan", "kutlama"], 1.5),
    "kavanoz": (kavanoz, ["etiket"], 1), "kara_tahta": (kara_tahta, ["menü", "atasözü", "duyuru"], 2), "kitabe": (kitabe, ["kitabe"], 1),
    "pankart": (pankart, ["etkinlik", "kutlama", "duyuru"], 1.5), "pasta": (pasta, ["kutlama"], 1),
}


def choose_font(kind: str, rng: random.Random) -> tuple[str, str]:
    while True:
        f = pick_font(rng)
        ad = Path(f).stem.split("-")[0]
        if ad in TEK_CIZGI if kind == "neon" else ad not in INCE or kind in ("kitap", "afis", "kupa"):
            return f, ad


def finish(src: Path, dst: Path, bloom: bool) -> tuple[int, int]:
    """Neon ve ışıklı tabelada mercek parlaması; WebP."""
    im = Image.open(src).convert("RGB")
    if bloom:
        hot = im.point(lambda v: max(0, v - 150) * 1.6)
        for k, a in ((0.01, 0.2), (0.04, 0.2), (0.1, 0.18)):
            im = ImageChops.screen(im, hot.filter(ImageFilter.GaussianBlur(k * im.width)).point(lambda v, a=a: v * a))
    im.save(dst, quality=93, method=4)
    return im.size


def produce(assets: Path, out: Path, n: int, part: str, seed: int, spp: int, gpu: bool, only: str = "") -> None:
    import bpy

    c = bpy.context.scene.cycles
    bpy.context.scene.render.engine = "CYCLES"
    if gpu:
        p = bpy.context.preferences.addons["cycles"].preferences
        p.compute_device_type = "OPTIX"
        p.get_devices()
        for d in p.devices:
            d.use = d.type == "OPTIX"
        if not any(d.use for d in p.devices):
            raise RuntimeError("OptiX kartı yok")
        c.device, c.denoising_use_gpu = "GPU", True
    c.denoiser = "OPENIMAGEDENOISE"
    out.mkdir(parents=True, exist_ok=True)
    log = out / f"kayit-{part.replace('/', '-')}.jsonl"
    done = {json.loads(x)["id"] for f in out.glob("kayit-*.jsonl") for x in f.read_text(encoding="utf-8").splitlines() if x.strip()}
    i0, k = map(int, part.split("/"))
    names = [x for x in SAHNELER if not only or x in only.split(",")]
    with open(log, "a", encoding="utf-8") as f, tempfile.TemporaryDirectory() as tmp:
        for i in range(i0, n, k):
            if f"{seed}-{i}" in done:
                continue
            try:
                row = one(bpy, assets, out, Path(tmp), f"{seed}-{i}", names, spp)
            except Exception:  # noqa: BLE001 - tek bozuk sahne üretimi durdurmasın; kaydı yazılır ki yeniden denenmesin
                traceback.print_exc()
                row = {"id": f"{seed}-{i}", "hata": True}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()


def one(bpy, assets: Path, out: Path, tmp: Path, ident: str, names: list[str], spp: int) -> dict:
    """Bir sahne: her şey kimlikten türer, aynı kimlik aynı görseli verir."""
    rng = random.Random(f"sahne-{ident}")
    kind = rng.choices(names, [SAHNELER[x][2] for x in names])[0]
    build, kinds, _ = SAHNELER[kind]
    font, ad, size = *choose_font(kind, rng), rng.choice(BOYUT)
    t = phrase(rng.choice(kinds), rng, 0 if ad in EL_YAZISI else 0.25)
    t = upper(t) if small_caps(font) else t
    s = Scene(bpy, assets, tmp, rng)
    info = build(s, t, font)
    yaw, pitch = math.radians(rng.triangular(-38, 38, 0)), math.radians(rng.triangular(-22, 14, -4))
    lens, fstop = rng.choice([28, 35, 50, 50, 70]), 8.0
    if (m := info.get("masa")) in ("üst", "pasta"):
        yaw, pitch, lens, fstop = yaw * 0.6, math.radians(rng.uniform(38, 78)), rng.choice([35, 50, 70]), rng.choice([5.6, 8, 11])
    elif m:
        yaw, pitch, lens, fstop = yaw * 0.4, math.radians(rng.uniform(6, 26)), rng.choice([50, 70, 85]), rng.choice([5.6, 8])
    fill = rng.uniform(0.34, 0.6) if m == "yan" else rng.uniform(0.42, 0.62) if m == "pasta" else rng.uniform(0.55, 0.86)
    dx, dy = (max(q[k] for q in s.pts) - min(q[k] for q in s.pts) for k in (0, 1 if m in ("üst", "pasta") else 2))
    if (dx > 1.7 * dy and size[0] < size[1]) or (dy > 1.4 * dx and size[0] > size[1]):  # uzun yazı dik kadrajda küçücük kalıyor
        size = size[::-1]
    s.camera(size, yaw, pitch, fill, lens, fstop)
    d = math.degrees(abs(yaw))
    onden = rng.choice(["karşıdan görünüm", ""]) if d < 7 else ""
    info["aci"] = "yandan görünüm" if d > 20 else "yukarıdan görünüm" if math.degrees(pitch) > 55 else onden
    s.shoot(tmp / "son.png", spp)
    w, h = finish(tmp / "son.png", out / f"{ident}.webp", info.get("bloom", False))
    return {"id": ident, "tur": kind, "yazi": t, "tr": captions(rng, t, info), "font": Path(font).stem, "width": w, "height": h}


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Türkçe yazılı gerçekçi sahneler")
    p.add_argument("is_", metavar="is", choices=["varlik", "uret"])
    p.add_argument("--assets", type=Path, default=Path("data/sahne"))
    p.add_argument("--out", type=Path, default=Path("data/sahne_uretim"))
    p.add_argument("--n", type=int, default=3000)
    p.add_argument("--part", default="0/1", help="i/n: n makineden i. parça")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--spp", type=int, default=64)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--only", default="", help="yalnız bu sahneler (virgülle)")
    a = p.parse_args(argv)
    if a.is_ == "varlik":
        download(a.assets)
    else:
        produce(a.assets, a.out, a.n, a.part, a.seed, a.spp, not a.cpu, a.only)


if __name__ == "__main__":
    main()
