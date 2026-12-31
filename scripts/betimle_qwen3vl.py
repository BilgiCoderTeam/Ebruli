"""Ebruli 3.0.0 icin Qwen3-VL-8B-Instruct ile toplu, kaldigi yerden devam eden TR + EN betimleme.
Cikti bicimi ebruli/data/caption.py ve ingilizce.jsonl ile birebir uyumludur.
SIGTERM/SIGINT geldiginde mevcut yigini diske yazar ve temiz cikar (nobetci.py ile uyumlu).
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import re
import signal
import sys
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"
SYSTEM = (
    "Görsel üreten bir yapay zeka modeli için fotoğrafı betimliyorsun. "
    "Yalnızca gördüğünü yaz; tarih bilgisi, yorum, his veya 'görüntü/fotoğraf' sözcükleri kullanma. "
    "Okunabilen yazı varsa tırnak içinde harfi harfine yaz. "
    "Sadece geçerli JSON döndür, başka hiçbir şey yazma: "
    '{"tr_uzun": "2-3 cümle ayrıntılı Türkçe tarif (nesneler, renk, malzeme, mimari, ışık)", '
    '"tr_kisa": "2-6 kelimelik kısa Türkçe istem", '
    '"en_uzun": "2-3 sentences detailed English description of the exact same scene", '
    '"en_kisa": "2-6 word short English prompt"}'
)
FOREIGN_TR = re.compile(r"[^\W\d_a-zA-ZçğıöşüÇĞİÖŞÜâîûÂÎÛéèáóñäßÄ\"'.,:;!?()\-/ ]")

STOP = False


def _on_stop(signum, _frame):
    global STOP
    STOP = True
    print(f"[betimle] sinyal {signum} alindi, mevcut yigin bitince durulacak.", flush=True)


def _clean_tr(s: str, konu: str) -> str:
    s = " ".join(str(s or "").split())
    s = FOREIGN_TR.sub("", s)
    if konu:
        s = s.replace(f'"{konu}"', konu)
    return s.strip()


def _clean_en(s: str) -> str:
    return " ".join(str(s or "").split()).strip()


def _parse_json(raw: str) -> dict | None:
    raw = raw.strip()
    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.S).strip()
    m = re.search(r"\{.*\}", raw, flags=re.S)
    if m:
        try:
            j = json.loads(m.group(0))
            if isinstance(j, dict):
                return j
        except Exception:
            pass
    # Kesilmis JSON'dan alanlari kurtar
    out = {}
    for k in ("tr_uzun", "tr_kisa", "en_uzun", "en_kisa"):
        mk = re.search(rf'"{k}"\s*:\s*"((?:[^"\\]|\\.)*)"', raw)
        if mk:
            try:
                out[k] = json.loads(f'"{mk.group(1)}"')
            except Exception:
                out[k] = mk.group(1)
    return out or None


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out-tr", required=True)
    p.add_argument("--out-en", required=True)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--side", type=int, default=560)
    a = p.parse_args()

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _on_stop)

    done_ids: set[str] = set()
    out_tr = Path(a.out_tr)
    out_en = Path(a.out_en)
    if out_tr.exists():
        for line in out_tr.open(encoding="utf-8"):
            if line.strip():
                try:
                    done_ids.add(json.loads(line)["id"])
                except Exception:
                    pass

    todo = []
    root = Path(a.root)
    for line in open(a.manifest, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("source") != "commons_81il":
            continue
        if r["id"] in done_ids:
            continue
        img_p = root / r["image"]
        if img_p.exists():
            todo.append((r["id"], img_p, r["tr"][0].removesuffix(" fotoğrafı")))

    print(f"[betimle] tamamlanan={len(done_ids)}, kalan={len(todo)}", flush=True)
    if not todo:
        print("[betimle] HEPSI TAMAM", flush=True)
        return

    t0 = time.time()
    processor = AutoProcessor.from_pretrained(MODEL_ID, padding_side="left")
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="cuda",
    ).eval()
    print(f"[betimle] {MODEL_ID} yuklendi ({time.time() - t0:.1f} sn, VRAM={torch.cuda.memory_allocated()/1e9:.1f} GB)", flush=True)

    ftr = out_tr.open("a", encoding="utf-8")
    fen = out_en.open("a", encoding="utf-8")
    ok_cnt = 0
    fb_cnt = 0
    t_run = time.time()

    try:
        for idx in range(0, len(todo), a.batch):
            if STOP:
                print(f"[betimle] durduruldu: bu oturumda {ok_cnt} islendi, kaldigi yerden surer.", flush=True)
                sys.exit(3)

            chunk = todo[idx : idx + a.batch]
            imgs, texts, meta = [], [], []
            for rid, img_p, konu in chunk:
                try:
                    im = Image.open(img_p).convert("RGB")
                    im.thumbnail((a.side, a.side))
                except Exception:
                    continue
                ask = (
                    f"Arşiv konusu: {konu}. Görselde gerçekten varsa bu yer/nesne adını kullan, "
                    "yoksa sadece gördüğünü betimle. Konu adını tırnağa alma."
                )
                msgs = [
                    {"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": im},
                            {"type": "text", "text": ask},
                        ],
                    },
                ]
                prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
                imgs.append(im)
                texts.append(prompt)
                meta.append((rid, konu))

            if not imgs:
                continue

            inputs = processor(text=texts, images=imgs, padding=True, return_tensors="pt").to("cuda")
            with torch.inference_mode():
                gen_ids = model.generate(
                    **inputs,
                    max_new_tokens=320,
                    do_sample=False,
                    pad_token_id=processor.tokenizer.pad_token_id or processor.tokenizer.eos_token_id,
                )
            in_len = inputs.input_ids.shape[1]
            decoded = processor.batch_decode(gen_ids[:, in_len:], skip_special_tokens=True)

            for (rid, konu), raw in zip(meta, decoded, strict=True):
                j = _parse_json(raw)
                tr_u = _clean_tr(j.get("tr_uzun", "") if j else "", konu)
                tr_k = _clean_tr(j.get("tr_kisa", "") if j else "", konu)
                en_u = _clean_en(j.get("en_uzun", "") if j else "")
                en_k = _clean_en(j.get("en_kisa", "") if j else "")

                if len(tr_u) < 25:
                    tr_u = f"{konu}, Türkiye'den doğal ışık altında çekilmiş gerçekçi sahne."
                    tr_k = konu
                    fb_cnt += 1
                if not tr_k or len(tr_k) < 3:
                    tr_k = konu
                tr_list = [tr_u, tr_k] if tr_k != tr_u else [tr_u]
                ftr.write(json.dumps({"id": rid, "tr": tr_list}, ensure_ascii=False) + "\n")

                if len(en_u) >= 20:
                    en_list = [en_u, en_k] if (en_k and en_k != en_u) else [en_u]
                    fen.write(json.dumps({"id": rid, "en": en_list}, ensure_ascii=False) + "\n")

                ok_cnt += 1

            ftr.flush()
            fen.flush()
            del inputs, gen_ids
            if ok_cnt % (a.batch * 10) == 0 or idx + a.batch >= len(todo):
                dt = max(0.1, time.time() - t_run)
                rate = ok_cnt / dt
                rem_min = (len(todo) - ok_cnt) / max(0.05, rate) / 60.0
                print(
                    f"[betimle] {len(done_ids) + ok_cnt}/{len(done_ids) + len(todo)} "
                    f"({rate:.2f} img/sn, kalan ~{rem_min:.1f} dk, fallback={fb_cnt})",
                    flush=True,
                )
    finally:
        ftr.close()
        fen.close()
        del model
        gc.collect()
        torch.cuda.empty_cache()

    print(f"[betimle] BITTI: yeni={ok_cnt}, fallback={fb_cnt}, sure={(time.time()-t_run)/60:.1f} dk", flush=True)


if __name__ == "__main__":
    main()
