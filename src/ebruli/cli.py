from __future__ import annotations

import argparse
import os


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="ebruli", description="Türkçe text-to-image: Z-Image ince ayarı")
    p.add_argument("-c", "--config", default="configs/lora_768.yaml")
    s = p.add_subparsers(dest="cmd", required=True)
    c = s.add_parser("collect", help="kaynaktan veri topla")
    c.add_argument("source")
    c.add_argument("-n", "--limit", type=int, required=True, help="bu kaynaktan toplam kaç örnek olsun")
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--workers", type=int, default=16)
    m = s.add_parser("merge", help="başka makinede toplanmış klasörü ana veriye kat")
    m.add_argument("folder")
    s.add_parser("report", help="toplanan verinin özeti")
    s.add_parser("latents", help="görselleri VAE'den geçirip önbelleğe al")
    s.add_parser("train", help="LoRA eğit; varsa son kayıttan sürer")
    j = s.add_parser("join", help="üst üste eğitilmiş LoRA'ları tek LoRA yap")
    j.add_argument("parts", nargs="+")
    j.add_argument("--out", required=True)
    g = s.add_parser("sample", help="görsel üret")
    g.add_argument("prompts", nargs="*")
    g.add_argument("--lora")
    g.add_argument("--out", default="outputs/samples")
    g.add_argument("--steps", type=int, default=30)
    g.add_argument("--size", type=int, default=1024)
    g.add_argument("--compare", action="store_true", help="solda taban model, sağda LoRA")
    g.add_argument("--zengin", metavar="LORA", help="istem yardımcısı: kısa Türkçe istemi ayrıntılı İngilizce tarife çevirir")
    g.add_argument("--dil", metavar="LORA", help="dil parçası: Türkçe isteği modelin kendi metin kodlayıcısı İngilizceye döker")
    g.add_argument("--dene", type=int, default=1, help="yazılı istemde en çok kaç kez çizilsin; yazısı doğru çıkan ilk görsel seçilir")
    g.add_argument("--okuyucu", nargs="+", metavar="LORA", help="--dene için harf okuyucusu")
    g.add_argument("--ipucusuz", action="store_true", help="tırnaktaki yazının harflerini isteme ekleme")
    a = p.parse_args(argv)
    if a.cmd == "sample" and a.dene > 1 and not a.okuyucu:
        p.error("--dene için --okuyucu gerekli: yazının doğru olduğu ancak okunarak anlaşılır")

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")  # değişen boylarda bellek parçalanmasın
    from .config import load

    cfg = load(a.config)
    if a.cmd == "collect":
        from .data.collect import collect
        from .data.sources import SOURCES

        if a.source not in SOURCES:
            p.error(f"kaynaklar: {', '.join(SOURCES)}")
        print(dict(collect(a.source, a.limit, cfg.data.root, cfg.data.manifest, a.seed, cfg.data.min_side, a.workers)))
    elif a.cmd == "merge":
        from .data.collect import merge

        print(dict(merge(a.folder, cfg.data.root, cfg.data.manifest)))
    elif a.cmd == "report":
        from .data.collect import report

        print(report(cfg.data.manifest))
    elif a.cmd == "latents":
        from .data.latents import build

        print(f"{build(cfg)} yeni latent")
    elif a.cmd == "join":
        from .model import join

        join(a.parts, a.out)
    elif a.cmd == "train":
        from .train import train

        train(cfg)
    else:
        from .sample import PROMPTS, generate

        for path in generate(cfg, a.lora, a.prompts or PROMPTS, a.out, steps=a.steps, size=a.size, compare=a.compare,
                             tries=a.dene, readers=a.okuyucu, helper=a.zengin, hint=not a.ipucusuz, dil=a.dil):
            print(path)


if __name__ == "__main__":
    main()
