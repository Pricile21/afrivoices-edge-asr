# -*- coding: utf-8 -*-
# web_lm_build.py â€” construit les KenLM 4-gram Ã©tendus (som CC-100 + kln Zenodo)
# Recette cellules 18-19. Tourne sur l'instance #2 (normalize via omni_convert_data).
# Sortie : lm_v3/{lang}_final_4gram.binary pour les 6 langues (som/kln = corpus web Ã©tendu).
import os, sys, subprocess
sys.path.insert(0, "/scratch")
from omni_convert_data import normalize
import pandas as pd

LM_DIR   = os.environ.get("LM_DIR", "/scratch/afrivoices_data/lm_v3")
LMPLZ    = os.environ.get("LMPLZ", "/root/kenlm/build/bin/lmplz")
BUILDBIN = os.environ.get("BUILDBIN", "/root/kenlm/build/bin/build_binary")
LANGS = ["kik", "luo", "kln", "mas", "som", "swa"]
BIG   = {"som", "kln"}   # seules langues Ã©tendues avec du web

def _load(lang):
    p = os.path.join(LM_DIR, f"train_{lang}.txt")
    return [l.strip() for l in open(p, encoding="utf-8") if l.strip()] if os.path.exists(p) else []

# --- Somali : CC-100 (~78 Mo) ---
so_xz, so_txt = "/scratch/so.txt.xz", "/scratch/so.txt"
if not os.path.exists(so_txt):
    print(">>> download Somali CC-100...", flush=True)
    subprocess.run(f"wget -q https://data.statmt.org/cc-100/so.txt.xz -O {so_xz} && unxz -f {so_xz}",
                   shell=True, check=True)
som = _load("som"); seen = set(som); n = 0
for line in open(so_txt, encoding="utf-8", errors="ignore"):
    t = normalize(line, "som")
    if t and len(t) > 3 and t not in seen:
        seen.add(t); som.append(t); n += 1
open(os.path.join(LM_DIR, "train_som_big.txt"), "w", encoding="utf-8").write("\n".join(som) + "\n")
print(f"som : +{n:,} CC-100 -> {len(som):,} lignes", flush=True)

# --- Kalenjin : Zenodo waleghwa ---
kln_csv = "/scratch/kln.csv"
subprocess.run(
    f"wget -q -O {kln_csv} https://raw.githubusercontent.com/waleghwa/low-resource-language-data/main/Kalenjin-Kiswahili-Parallel-Corpus.csv",
    shell=True)
kln = _load("kln"); seen = set(kln); n = 0
try:
    df = pd.read_csv(kln_csv, encoding="latin-1", on_bad_lines="skip")
    col = [c for c in df.columns if "kalenjin" in c.lower()] or [df.columns[0]]
    for v in df[col[0]].astype(str):
        t = normalize(v, "kln")
        if t and len(t) > 3 and t not in seen:
            seen.add(t); kln.append(t); n += 1
except Exception as e:
    print("kln csv err:", e, flush=True)
open(os.path.join(LM_DIR, "train_kln_big.txt"), "w", encoding="utf-8").write("\n".join(kln) + "\n")
print(f"kln : +{n:,} Zenodo -> {len(kln):,} lignes", flush=True)

# --- KenLM 4-gram pour les 6 (som/kln = big, autres = base) ---
for lang in LANGS:
    txt  = os.path.join(LM_DIR, f"train_{lang}_big.txt" if lang in BIG else f"train_{lang}.txt")
    arpa = os.path.join(LM_DIR, f"{lang}_final_4gram.arpa")
    binp = os.path.join(LM_DIR, f"{lang}_final_4gram.binary")
    if not os.path.exists(txt):
        print(f"[{lang}] pas de corpus, skip", flush=True); continue
    r = subprocess.run(f"{LMPLZ} -o 4 --text {txt} --arpa {arpa} --discount_fallback",
                       shell=True, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"[{lang}] lmplz ERR:", r.stderr[-200:], flush=True); continue
    subprocess.run(f"{BUILDBIN} {arpa} {binp}", shell=True, capture_output=True, text=True)
    tag = " (ETENDU web)" if lang in BIG else ""
    ok = "OK" if os.path.exists(binp) else "ECHEC"
    print(f"[{lang}] 4-gram {ok}{tag}", flush=True)

print("=== web-LM construits (lm_v3/*_final_4gram.binary) ===", flush=True)
