"""Ebruli 2.6.0 (erken erişim): Türkçe yazıdan görsel. Tek dosya; diffusers ve transformers yeterli.

    from ebruli_pipeline import Ebruli
    ebruli = Ebruli.from_pretrained("bilgicoderteam/Ebruli")
    gorsel, tarif = ebruli("Kapadokya'da balonlar", seed=1)
    ebruli.kaydet(gorsel, "balonlar.png")

Görselin içine yazı isteniyorsa tırnak içinde verilir: 'Üzerinde "Işıklı Köşk" yazan mavi tabela'
"""

from __future__ import annotations

import gc
import itertools
import random
import re
from pathlib import Path

import torch
from PIL import Image
from PIL.PngImagePlugin import PngInfo
from safetensors.torch import load_file

SURUM = "2.6.0"
TABAN, TABAN_SURUM = "Tongyi-MAI/Z-Image", "04cc4abb7c5069926f75c9bfde9ef43d49423021"
GORSEL_LORA = "ebruli-2.5.0.safetensors"  # çizen ağırlıklar 2.6.0'da değişmedi
# İsteği anlayan iki parça: tırnaklı yazı istenince eskisi yazıyı daha iyi koruyor, ötekilerde yenisi daha iyi anlıyor
DIL_LORA = {"genel": "ebruli-dil-2.6.0.safetensors", "yazi": "ebruli-dil-2.5.0.safetensors"}

TIRNAK = re.compile(r'"([^"]+)"|“([^”]+)”')
TURKCE = re.compile(r"[ğüşıöçİĞÜŞÖÇ]|(?i:\b(bir|ve|yazan|beyaz|siyah|tabela|duvar)\b)")
KISI = re.compile(
    r"\b(girls?|boys?|wom[ae]n|m[ae]n|lady|ladies|child(ren)?|kids?|teen\w*|person|people|student\w*|bride|mother|daughter|sister|princess|nurse|dancer\w*|"
    r"anime|manga|characters?|portrait|k[ıi]z|k[ıi]z(ı|lar|lari|ları)|kad[ıi]n\w*|çocuk\w*|genç\w*|öğrenci\w*|gelin\w*|anne\w*|prenses\w*|hemşire\w*|insan\w*|"
    r"erkek\w*|adam\w*|portre\w*)\b", re.IGNORECASE)
UZAK = "nudity, cleavage, revealing clothes, lingerie, swimsuit, sexualized, suggestive pose, exaggerated breasts"
YAZISIZ = "text, letters, words, caption, handwriting, watermark, signature"
EMIR = "Turkish image request to English. Keep quoted text exactly.\n\n"
XMP = """<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?>
<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about=""
 xmlns:Iptc4xmpExt="http://iptc.org/std/Iptc4xmpExt/2008-02-29/" xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreatorTool="Ebruli {s}"
 Iptc4xmpExt:DigitalSourceType="http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"/></rdf:RDF></x:xmpmeta>
<?xpacket end="w"?>"""


def harfler(istem: str) -> str:
    """Tırnaktaki yazının harflerini istemin sonuna tek tek ekler: kodlayıcı heceleri görür, harfleri değil."""
    s = [w for t in TIRNAK.findall(istem) for w in "".join(t).split()]
    if not s:
        return istem
    ad = "Yazının harfleri" if TURKCE.search(TIRNAK.sub("", istem)) else "Letters of the text"
    return f"{istem.rstrip(' .')}. {ad}: {', '.join(' '.join(w) for w in s)}."


class Ebruli:
    def __init__(self, tok, kod, net, vae, kayma: float, cihaz: str, az_bellek: bool):
        self.tok, self.kod, self.net, self.vae, self.kayma, self.cihaz, self.az_bellek = tok, kod, net, vae, kayma, cihaz, az_bellek
        self.dil_acik: str | None = None

    @classmethod
    def from_pretrained(cls, yer: str = "bilgicoderteam/Ebruli", cihaz: str = "cuda", az_bellek: bool | None = None, **hub) -> Ebruli:
        """`yer`: Hugging Face deposu ya da klasör. `az_bellek`: parçalar karta sırayla girer; None ise kartın belleğine göre seçilir."""
        from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler, ZImageTransformer2DModel
        from transformers import AutoTokenizer, Qwen3Model

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError("Ebruli bf16 destekli bir NVIDIA kartı ister (RTX 30 ve sonrası, L4, A100...). Colab'ın ücretsiz T4'ü bu kodla çalışmaz.")
        if az_bellek is None:
            az_bellek = torch.cuda.get_device_properties(0).total_memory < 30e9

        def dosya(ad: str) -> str:
            if (Path(yer) / ad).exists():
                return str(Path(yer) / ad)
            from huggingface_hub import hf_hub_download

            return hf_hub_download(yer, ad, **hub)

        o = {"revision": TABAN_SURUM}
        tok = AutoTokenizer.from_pretrained(TABAN, subfolder="tokenizer", **o)
        kod = Qwen3Model.from_pretrained(TABAN, subfolder="text_encoder", torch_dtype=torch.bfloat16, **o).eval().requires_grad_(False)
        net = ZImageTransformer2DModel.from_pretrained(TABAN, subfolder="transformer", torch_dtype=torch.bfloat16, **o).eval().requires_grad_(False)
        vae = AutoencoderKL.from_pretrained(TABAN, subfolder="vae", torch_dtype=torch.float32, **o).eval().requires_grad_(False)
        kayma = float(FlowMatchEulerDiscreteScheduler.load_config(TABAN, subfolder="scheduler", **o)["shift"])
        e = cls(tok, kod, net, vae, kayma, cihaz, az_bellek)
        e._gorsel_lora(load_file(dosya(GORSEL_LORA)))
        for ad, yol in DIL_LORA.items():
            e._dil_lora(ad, load_file(dosya(yol)))
        if not az_bellek:
            for m in (kod, net, vae):
                m.to(cihaz)
        return e

    @torch.no_grad()
    def _gorsel_lora(self, sd: dict) -> None:
        """Görsel modelin LoRA'sı ağırlığa eritilir (alpha = rank)."""
        for k in [k.removesuffix(".lora_A.weight") for k in sd if k.endswith(".lora_A.weight")]:
            w = self.net.get_submodule(k.removeprefix("transformer.")).weight
            a, b = (sd[f"{k}.lora_{x}.weight"].to(self.cihaz).float() for x in "AB")
            w.copy_((w.to(self.cihaz).float() + b @ a).to(w))

    def _dil_lora(self, ad: str, sd: dict) -> None:
        """Dil parçaları yalnız isteği yorumlarken açılır; metni kodlarken Z-Image'ın kendi kodlayıcısı çalışır."""
        for k in [k.removesuffix(".lora_A.weight") for k in sd if k.endswith(".lora_A.weight")]:
            m = self.kod.get_submodule(k)
            for h in "AB":
                m.register_buffer(f"dil_{ad}_{h}", sd[f"{k}.lora_{h}.weight"].to(torch.bfloat16), persistent=False)

            def ekle(m, x, y, ad=ad):
                return y + (x[0] @ getattr(m, f"dil_{ad}_A").T) @ getattr(m, f"dil_{ad}_B").T if self.dil_acik == ad else y

            m.register_forward_hook(ekle)

    def _al(self, m):
        """Az bellekte: parçayı karta alır, ötekileri çıkarır."""
        if self.az_bellek:
            for x in (self.kod, self.net, self.vae):
                if x is not m and next(x.parameters()).device.type != "cpu":
                    x.to("cpu")
            gc.collect()
            torch.cuda.empty_cache()
            m.to(self.cihaz)
        return m

    @torch.no_grad()
    def yorumla(self, istek: str, en_cok: int = 200) -> str:
        """Kısa Türkçe istek → İngilizce tarif. Ek model yoktur, Z-Image'ın kendi metin kodlayıcısı yapar."""
        kod = self._al(self.kod)
        bas = kod.get_input_embeddings().weight.float()
        s = self.tok.apply_chat_template([{"role": "user", "content": EMIR + istek}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = self.tok(s, add_special_tokens=False, return_tensors="pt").input_ids.to(self.cihaz)
        son, gecmis, cikti = {self.tok.eos_token_id, self.tok.convert_tokens_to_ids("<|im_end|>")}, None, []
        self.dil_acik = "yazi" if TIRNAK.search(istek) else "genel"
        try:
            for _ in range(en_cok):
                r = kod(input_ids=ids, past_key_values=gecmis, use_cache=True)
                gecmis, t = r.past_key_values, int((r.last_hidden_state[0, -1].float() @ bas.T).argmax())
                if t in son:
                    break
                cikti.append(t)
                ids = torch.tensor([[t]], device=self.cihaz)
        finally:
            self.dil_acik = None
        return self.tok.decode(cikti).strip()

    @torch.no_grad()
    def _kodla(self, metin: str) -> list[torch.Tensor]:
        s = self.tok.apply_chat_template([{"role": "user", "content": metin}], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        ids = self.tok(s, truncation=True, max_length=512, return_tensors="pt").input_ids.to(self.cihaz)
        return [self._al(self.kod)(input_ids=ids, use_cache=False, output_hidden_states=True).hidden_states[-2][0]]

    @torch.no_grad()
    def __call__(self, istek: str, width: int = 1024, height: int = 1024, steps: int = 30, guidance: float = 4.0, seed: int | None = None,
                 yorumla: bool = True, uzak: str = "") -> tuple[Image.Image, str]:
        """Dönen: görsel ve Ebruli'nin isteği nasıl anladığı. `yorumla=False`: istek olduğu gibi kullanılır. `uzak`: görselde istenmeyenler."""
        if width % 16 or height % 16:
            raise ValueError("width ve height 16'nın katı olmalı")
        istek, yazi = " ".join(istek.split()), ["".join(t) for t in TIRNAK.findall(istek)]
        tarif = self.yorumla(istek) if yorumla else istek
        if not tarif or not all(f'"{y}"' in tarif for y in yazi):
            tarif = istek  # tırnaktaki yazı bozulduysa yorum kullanılmaz
        istem = harfler(tarif) if yazi or tarif == istek else f"{tarif.rstrip('.')}. {istek}"
        olumsuz = ", ".join(x for x in (uzak, UZAK if KISI.search(istem) else "", "" if yazi else YAZISIZ) if x)
        metin, bos = self._kodla(istem), self._kodla(olumsuz)

        seed = random.randrange(2**31) if seed is None else seed
        x = torch.randn(1, 16, height // 8, width // 8, generator=torch.Generator(self.cihaz).manual_seed(seed), device=self.cihaz)
        u = torch.linspace(1, 1 / steps, steps)
        s = torch.cat([self.kayma * u / (1 + (self.kayma - 1) * u), torch.zeros(1)]).to(x)
        net = self._al(self.net)

        def hiz(metin: list[torch.Tensor], a: torch.Tensor) -> torch.Tensor:
            return -net([x[0].to(torch.bfloat16).unsqueeze(1)], (1 - a[None]).to(torch.bfloat16), metin, return_dict=False)[0][0].squeeze(1)[None].float()

        for a, b in itertools.pairwise(s):
            v = hiz(metin, a)
            x = x + (b - a) * (v + guidance * (v - hiz(bos, a)))
        vae = self._al(self.vae)
        g = vae.decode(x / vae.config.scaling_factor + vae.config.shift_factor, return_dict=False)[0][0]
        return Image.fromarray(((g.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()), tarif

    @staticmethod
    def kaydet(gorsel: Image.Image, yol: str | Path) -> None:
        """PNG'nin içine "yapay zekâ ile üretildi" bilgisini yazar; görüntü değişmez. Lisans bu bilginin silinmemesini ister."""
        b = PngInfo()
        b.add_itxt("Software", f"Ebruli {SURUM}")
        b.add_itxt("Comment", f"Yapay zekâ ile üretildi: Ebruli {SURUM}, https://ebruli.art")
        b.add_itxt("XML:com.adobe.xmp", XMP.format(s=SURUM))
        gorsel.save(yol, "PNG", pnginfo=b)
