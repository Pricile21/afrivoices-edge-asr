# -*- coding: utf-8 -*-
# train.py (batch 2, accum 16 = batch effectif 32) â€” reprend du dernier checkpoint.
import os

# ===== cell 3 =====
# â”€â”€ Cellule 2 : Configuration centrale (seul endroit Ã  modifier entre runs) â”€â”€â”€
import os, torch

CONFIG = {
    # â”€â”€ IdentitÃ© du run
    "run_name":     "wbertcur",
    "hub_model_id": "Pricile/mms300m-afrivoices",

    # â”€â”€ Tokens HuggingFace
    "hf_token":       os.environ.get("HF_TOKEN", ""),
    "hf_write_token": os.environ.get("HF_WRITE_TOKEN", ""),

    # â”€â”€ ModÃ¨le de base : repart de zÃ©ro depuis MMS-300M brut
    "base_model":      "facebook/w2v-bert-2.0",  # MIT, 580M, Conformer (modele gagnant kinyarwanda)
    "start_revision":  "main",  # cold-start : tete CTC neuve sur encodeur pre-entraine

    # â”€â”€ HyperparamÃ¨tres entraÃ®nement
    "max_steps":      20_000,
    "learning_rate":  5e-5,  # valeur du gagnant kinyarwanda (from-scratch w2v-bert)
    "warmup_steps":   1000,  # warmup plus long pour cold-start (tete CTC neuve)
    "batch_size":     2,
    "grad_accum":     16,
    "max_grad_norm":  0.5,
    "dropout":        0.05,
    "layerdrop":      0.0,  # 0.025 incompatible avec gradient_checkpointing (CheckpointError)
    "unfreeze_step":  99_999,

    # â”€â”€ Audio
    "max_audio_s":     45.0,
    "max_audio_inf_s": 45.0,

    # â”€â”€ Validation pÃ©riodique
    "eval_per_lang":  2_000,
    "eval_steps":     500,  # suivi rapproche pour detecter toute derive plus vite
    "save_steps":     500,

    # â”€â”€ ReproductibilitÃ©
    "seed": 42,

    # â”€â”€ Chemins
    "output_dir": "/content/wbert_wbert1",
    "lm_dir":     "/content/lm",
    "hf_cache":   "/content/hf_home",

    # â”€â”€ Stockage Drive (monter avant : from google.colab import drive; drive.mount('/content/drive'))
    # Mettre None pour dÃ©sactiver et retomber sur le tÃ©lÃ©chargement HF classique.
    "drive_data_dir": "/scratch/afrivoices_data",
}

# output_dir sur Drive (persiste entre sessions Colab) -> permet une VRAIE reprise
# (optimiseur, scheduler LR, compteur de steps) via resume_from_checkpoint, au lieu
# de repartir a step 0 a chaque redemarrage (le compteur affiche redemarrait avant).
if CONFIG.get("drive_data_dir"):
    CONFIG["output_dir"] = os.path.join(CONFIG["drive_data_dir"], "checkpoints", CONFIG["run_name"])
    # lm_dir sur Drive aussi : extraction transcripts + LM KenLM prennent du
    # temps (parcourt tout le train set) -> persister pour ne pas refaire a
    # chaque session.
    CONFIG["lm_dir"] = os.path.join(CONFIG["drive_data_dir"], "lm_v2")  # v2 = texte sans mojibake

os.environ["HF_HOME"]            = CONFIG["hf_cache"]
os.environ["TRANSFORMERS_CACHE"] = CONFIG["hf_cache"]
os.environ["HF_DATASETS_CACHE"]  = CONFIG["hf_cache"] + "/datasets"
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"

DEVICE      = "cuda" if torch.cuda.is_available() else "cpu"
SAMPLE_RATE = 16_000

# output_dir cree APRES le montage Drive (cellule 9a) -> sinon Colab refuse
# de monter Drive dans un dossier deja non-vide (ValueError mountpoint).
for d in ["/content/parquet_tmp", CONFIG["output_dir"], CONFIG["lm_dir"]]:  # dossiers de sortie
    os.makedirs(d, exist_ok=True)

print(f"Device : {DEVICE}")
if DEVICE == "cuda":
    print(f"GPU    : {torch.cuda.get_device_name(0)}")
print(f"Run    : {CONFIG['run_name']} â€” reprend {CONFIG['base_model']}@{CONFIG['start_revision']}")
_drive_ok = CONFIG.get("drive_data_dir") and os.path.isdir(CONFIG["drive_data_dir"])
print(f"Drive  : {'âœ“ montÃ© â†’ ' + CONFIG['drive_data_dir'] if _drive_ok else 'âœ— non montÃ© (fallback HF)'}")

# ===== cell 4 =====
# â”€â”€ Cellule 3 : LANG_CHARS + normalize() â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# CRITIQUE : cette fonction doit Ãªtre identique au train ET Ã  l'infÃ©rence
import re, unicodedata

LANG_CHARS = {
    "kik":     set("abcdefghijklmnopqrstuvwxyz Ä©Å©'"),
    "luo":     set("abcdefghijklmnopqrstuvwxyz '"),
    "kln":     set("abcdefghijklmnopqrstuvwxyz '"),
    "mas":     set("abcdefghijklmnopqrstuvwxyz '"),
    "som":     set("abcdefghijklmnopqrstuvwxyz '"),
    "swa":     set("abcdefghijklmnopqrstuvwxyz '"),
    "som_mog": set("abcdefghijklmnopqrstuvwxyz '"),
}

# RÃ©paration mojibake : UTF-8 mal dÃ©codÃ© en Windows-1252. Surtout l'apostrophe
# typographique ' (U+2019) qui devient "Ã¢â‚¬â„¢". Touche 9% des lignes luo (12027
# occurrences, oÃ¹ "ng'" -> "ng ") et un peu som/kln. Sans rÃ©paration, normalize()
# supprime Ã¢/â‚¬/â„¢ -> l'apostrophe (dans le vocab, phonÃ¨me important en dholuo)
# est perdue Ã  l'entraÃ®nement ET dans le corpus KenLM.
_MOJIBAKE_FIXES = [
    ("Ã¢â‚¬â„¢", "'"), ("Ã¢â‚¬Ëœ", "'"), ("ÃƒÂ¢Ã¢â€šÂ¬Ã¢â€žÂ¢", "'"),
    ("Ã¢â‚¬Å“", " "), ("Ã¢â‚¬\x9d", " "), ('Ã¢â‚¬"', " "), ("Ã¢â‚¬â€œ", " "), ("Ã¢â‚¬â€", " "),
]

def normalize(text: str, lang: str) -> str:
    """Normalisation canonique â€” appliquÃ©e sur les labels ET les prÃ©dictions."""
    if not isinstance(text, str) or not text.strip():
        return ""
    for bad, good in _MOJIBAKE_FIXES:
        if bad in text:
            text = text.replace(bad, good)
    text = unicodedata.normalize("NFC", text.lower().strip())
    # apostrophe typographique rÃ©siduelle -> apostrophe ASCII (dans le vocab)
    text = text.replace("\u2019", "'").replace("\u2018", "'")
    allowed = LANG_CHARS.get(lang, set("abcdefghijklmnopqrstuvwxyz '"))
    text = "".join(c if c in allowed else " " for c in text)
    return re.sub(r"\s+", " ", text).strip()

# VÃ©rifications
assert normalize("  Bonjour Monde!  ", "swa") == "bonjour monde"
assert normalize("mÅ©tumia", "kik") == "mÅ©tumia"
assert normalize("habari | za", "swa") == "habari za"   # | â†’ espace, espaces fusionnÃ©s
assert normalize("engÃ¢â‚¬â„¢ kasarta", "kln") == "eng' kasarta"  # mojibake rÃ©parÃ©
print("âœ“ normalize() OK (avec rÃ©paration mojibake)")

# ===== cell 5 =====
# â”€â”€ Cellule 4 : Sources de donnÃ©es â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
LANG_REPOS = {
    "kik":     "Anv-ke/kikuyu",
    "luo":     "Anv-ke/Dholuo",
    "kln":     "Anv-ke/Kalenjin",
    "mas":     "Anv-ke/Maasai",
    "som":     "Anv-ke/Somali",
    "swa":     "DigitalUmuganda/Afrivoice_Swahili",
    "som_mog": "DigitalUmuganda/Afrivoice",   # Mogadishu â€” activÃ© (Ã©tait skippÃ©)
}

TRAIN_LANGS = ["kik", "luo", "kln", "mas", "som", "swa"]  # som_mog exclu : streaming HF gÃ¨le sur ce volume
EVAL_LANGS  = ["kik", "luo", "kln", "mas", "som", "swa"]

print("Sources configurÃ©es :")
for lang, repo in LANG_REPOS.items():
    print(f"  {lang:8s} â†’ {repo}")

# ===== cell 6 =====
# â”€â”€ Cellule 5 : Imports + helpers audio â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
import io, json, tarfile, tempfile, base64
import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
import librosa
from huggingface_hub import login, hf_hub_download, list_repo_files

login(token=CONFIG["hf_write_token"], add_to_git_credential=False)

_repo_file_cache = {}

def _sf_read(raw: bytes, sr: int) -> np.ndarray:
    arr, s = sf.read(io.BytesIO(raw), dtype="float32")
    if arr.ndim > 1:
        arr = arr.mean(axis=1)
    if s != sr:
        arr = librosa.resample(arr, orig_sr=s, target_sr=sr)
    return arr.astype(np.float32)

def decode_audio(v) -> np.ndarray:
    if v is None:
        return None
    if isinstance(v, dict):
        v = v.get("bytes")
    if v is None:
        return None
    raw = bytes(v) if not isinstance(v, bytes) else v
    try:
        return _sf_read(raw, SAMPLE_RATE)
    except Exception:
        pass
    try:
        return _sf_read(base64.b64decode(raw), SAMPLE_RATE)
    except Exception:
        return None

print("âœ“ Helpers audio chargÃ©s")

# ===== cell 7 =====
# â”€â”€ Cellule 6 : ItÃ©rateur parquet (kik, luo, kln, mas, som) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def _get_parquet_paths(lang: str, split: str) -> list:
    repo = LANG_REPOS[lang]
    if repo not in _repo_file_cache:
        _repo_file_cache[repo] = list(
            list_repo_files(repo, repo_type="dataset", token=CONFIG["hf_token"])
        )
    files = _repo_file_cache[repo]
    paths = sorted([f for f in files
                    if f.startswith(f"{split}/") and "audios" in f
                    and f.endswith(".parquet")])
    return paths or sorted([f for f in files
                             if f"/{split}/" in f and f.endswith(".parquet")])

def _iter_parquet_lang(lang: str, split: str, max_audio_s: float):
    drive_dir = CONFIG.get("drive_data_dir")
    local_dir = os.path.join(drive_dir, lang, split) if drive_dir else None

    if not local_dir or not os.path.isdir(local_dir):
        raise RuntimeError(
            f"[{lang}/{split}] Dossier Drive introuvable : {local_dir}\n"
            f"  â†’ Monter Drive : from google.colab import drive; drive.mount('/content/drive')\n"
            f"  â†’ Puis exÃ©cuter la cellule 9b pour prÃ©-tÃ©lÃ©charger les donnÃ©es."
        )

    local_files = sorted([
        os.path.join(local_dir, f)
        for f in os.listdir(local_dir) if f.endswith(".parquet")
    ])
    if not local_files:
        raise RuntimeError(
            f"[{lang}/{split}] Dossier Drive vide : {local_dir}\n"
            f"  â†’ ExÃ©cuter la cellule 9b pour prÃ©-tÃ©lÃ©charger les donnÃ©es."
        )

    print(f"  {lang}/{split}: {len(local_files)} parquets (Drive âœ“)", flush=True)
    n_ok = n_skip = 0
    for lp in local_files:
        try:
            for batch in pq.ParquetFile(lp).iter_batches(batch_size=50):
                for row in batch.to_pandas().itertuples(index=False):
                    ref = normalize(
                        str(getattr(row, "transcription", "") or
                            getattr(row, "actualSentence", "") or ""), lang)
                    if not ref:
                        n_skip += 1; continue
                    arr = decode_audio(getattr(row, "audio", None))
                    if arr is None:
                        n_skip += 1; continue
                    if len(arr) > int(max_audio_s * SAMPLE_RATE):
                        # Ne PAS tronquer : 'ref' correspond Ã  l'audio entier.
                        # Tronquer l'audio sans tronquer le texte dÃ©saligne la cible
                        # CTC (texte trop long pour l'audio restant) â†’ collapse vers blank.
                        n_skip += 1; continue
                    n_ok += 1
                    yield arr, ref, lang
        except Exception as e:
            print(f"  âœ— {lp}: {e}")
    print(f"    â†’ {n_ok} ok, {n_skip} skips", flush=True)

print("âœ“ _iter_parquet_lang dÃ©fini (Drive obligatoire â€” exÃ©cuter cellule 9b si absent)")

# ===== cell 8 =====
# â”€â”€ Cellule 7 : ItÃ©rateur Swahili (Parquet â€” dossier swh/ sur Drive) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# SchÃ©ma : audio_int16 (PCM int16 brut), sr (int), text, lang, dur

def iter_swa_samples(split: str, max_audio_s: float):
    drive_dir = CONFIG.get("drive_data_dir")
    swh_dir   = os.path.join(drive_dir, "swh") if drive_dir else None

    if not swh_dir or not os.path.isdir(swh_dir):
        raise RuntimeError(
            f"[swa/{split}] Dossier Drive introuvable : {swh_dir}\n"
            f"  â†’ Monter Drive et copier le dossier swh/ dans afrivoices_data/"
        )

    prefix      = "train" if split == "train" else "dev"
    local_files = sorted([
        os.path.join(swh_dir, f)
        for f in os.listdir(swh_dir)
        if f.startswith(prefix) and f.endswith(".parquet")
    ])

    if not local_files:
        raise RuntimeError(
            f"[swa/{split}] Aucun fichier {prefix}_*.parquet dans : {swh_dir}"
        )

    print(f"  swa/{split}: {len(local_files)} parquets (Drive âœ“)", flush=True)
    n_ok = n_skip = 0
    for lp in local_files:
        try:
            for batch in pq.ParquetFile(lp).iter_batches(batch_size=50):
                df = batch.to_pandas()
                for row in df.itertuples(index=False):
                    ref = normalize(str(getattr(row, "text", "") or ""), "swa")
                    if not ref:
                        n_skip += 1; continue

                    raw = getattr(row, "audio_int16", None)
                    sr  = int(getattr(row, "sr", SAMPLE_RATE))
                    if raw is None:
                        n_skip += 1; continue
                    try:
                        raw_b = bytes(raw) if not isinstance(raw, bytes) else raw
                        arr   = np.frombuffer(raw_b, dtype=np.int16).astype(np.float32) / 32768.0
                        if sr != SAMPLE_RATE:
                            arr = librosa.resample(arr, orig_sr=sr, target_sr=SAMPLE_RATE)
                        if len(arr) > int(max_audio_s * SAMPLE_RATE):
                            n_skip += 1; continue
                        n_ok += 1
                        yield arr, ref, "swa"
                    except Exception:
                        n_skip += 1
        except Exception as e:
            print(f"  âœ— {lp}: {e}")
    print(f"    â†’ {n_ok} ok, {n_skip} skips", flush=True)

print("âœ“ iter_swa_samples dÃ©fini (audio_int16 PCM, dossier swh/ sur Drive)")

# ===== cell 9 =====
# â”€â”€ Cellule 8 : Somali Mogadishu (DigitalUmuganda/Afrivoice) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# PrioritÃ© : Drive â†’ HF streaming (tÃ©lÃ©charge + traite + supprime shard par shard)
import sys

def _iter_som_mog_shard(lm_path: str, lt_path: str, max_audio_s: float):
    """Traite un shard manifest + audio, yield les samples."""
    import json as _json
    entries = []
    with open(lm_path, "r") as f:
        raw = f.read().strip()
        if raw.startswith("["):
            entries = _json.loads(raw)
        else:
            entries = [_json.loads(l) for l in raw.splitlines() if l.strip()]

    n_ok = n_skip = 0
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(lt_path, "r:xz") as tar:
            if sys.version_info >= (3, 12):
                tar.extractall(tmp, filter="data")
            else:
                tar.extractall(tmp)
        for e in entries:
            ref = normalize(
                str(e.get("transcription") or e.get("text") or
                    e.get("normalized_transcription") or ""), "som_mog")
            if not ref:
                n_skip += 1; continue
            af_name = str(e.get("audio_filepath", ""))
            af = os.path.join(tmp, af_name) if af_name else None
            if not af or not os.path.exists(af):
                bn = os.path.basename(af_name) if af_name else ""
                found = []
                for root, _, files in os.walk(tmp):
                    if bn in files:
                        found.append(os.path.join(root, bn))
                af = found[0] if found else None
            if not af:
                n_skip += 1; continue
            try:
                arr, _ = librosa.load(af, sr=SAMPLE_RATE, mono=True)
                arr = arr.astype(np.float32)
                if len(arr) > int(max_audio_s * SAMPLE_RATE):
                    n_skip += 1; continue
                n_ok += 1
                yield arr, ref, "som_mog"
            except:
                n_skip += 1
    return n_ok, n_skip


def iter_som_mog_samples(split: str, max_audio_s: float):
    drive_dir  = CONFIG.get("drive_data_dir")
    smog_drive = os.path.join(drive_dir, "som_mog", split) if drive_dir else None

    # â”€â”€ Cas 1 : donnÃ©es sur Drive â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
    if smog_drive and os.path.isdir(os.path.join(smog_drive, "audio")):
        manifest_dir = os.path.join(smog_drive, "manifests")
        audio_dir    = os.path.join(smog_drive, "audio")
        manifests    = sorted([f for f in os.listdir(manifest_dir) if f.endswith(".json")])
        if not manifests:
            raise RuntimeError(f"[som_mog/{split}] Dossier Drive vide : {smog_drive}")

        print(f"  som_mog/{split}: {len(manifests)} manifests (Drive âœ“)", flush=True)
        n_ok = n_skip = 0
        for mf in manifests:
            idx = mf.replace("manifest_", "").replace(".json", "")
            lm  = os.path.join(manifest_dir, mf)
            lt  = os.path.join(audio_dir, f"audio_{idx}.tar.xz")
            if not os.path.exists(lt):
                continue
            try:
                for sample in _iter_som_mog_shard(lm, lt, max_audio_s):
                    n_ok += 1
                    yield sample
            except Exception as e:
                print(f"  [som_mog] Erreur {mf}: {e}")
        print(f"  [som_mog/{split}] â†’ {n_ok} ok depuis Drive", flush=True)
        return

    # â”€â”€ Cas 2 : streaming HF (shard par shard, suppression aprÃ¨s traitement) â”€
    repo = "DigitalUmuganda/Afrivoice"
    print(f"  som_mog/{split}: Drive absent â†’ streaming HuggingFace", flush=True)

    if repo not in _repo_file_cache:
        _repo_file_cache[repo] = list(
            list_repo_files(repo, repo_type="dataset", token=CONFIG["hf_token"])
        )
    all_files = _repo_file_cache[repo]

    som_jsons = sorted([f for f in all_files
                        if f.endswith(".json") and "som" in f.lower()])
    if not som_jsons:
        print("[som_mog] Aucun fichier Somali trouvÃ© dans le repo"); return

    som_folder = som_jsons[0].split("/")[0] + "/"
    print(f"  som_mog/{split}: {len(som_jsons)} shards Ã  streamer", flush=True)

    hf_tmp = "/content/som_mog_tmp"
    os.makedirs(hf_tmp, exist_ok=True)

    n_ok = n_skip = 0
    for i, mpath in enumerate(som_jsons):
        fname = mpath.rsplit("/", 1)[-1]
        idx   = fname.replace("manifest_", "").replace(".json", "")
        tpath = f"{som_folder}audio_shards/audio_{idx}.tar.xz"
        if tpath not in all_files:
            continue

        lm = lt = None
        try:
            lm = hf_hub_download(repo, mpath, repo_type="dataset",
                                 token=CONFIG["hf_token"], local_dir=hf_tmp)
            lt = hf_hub_download(repo, tpath, repo_type="dataset",
                                 token=CONFIG["hf_token"], local_dir=hf_tmp)

            for sample in _iter_som_mog_shard(lm, lt, max_audio_s):
                n_ok += 1
                yield sample

        except Exception as e:
            print(f"  [som_mog] Erreur shard {idx}: {e}")
        finally:
            # Suppression immÃ©diate pour libÃ©rer l'espace disque
            for f in [lm, lt]:
                if f and os.path.exists(f):
                    try: os.remove(f)
                    except: pass

        if (i + 1) % 10 == 0:
            print(f"  [som_mog] {i+1}/{len(som_jsons)} shards traitÃ©s"
                  f" ({n_ok} samples)", flush=True)

    print(f"  [som_mog/{split}] â†’ {n_ok} ok, {n_skip} skips (HF streaming)", flush=True)

print("âœ“ iter_som_mog_samples dÃ©fini (Drive prioritaire, HF streaming en fallback)")

# ===== cell 10 =====
# â”€â”€ Cellule 9 : iter_raw_samples â€” point d'entrÃ©e unifiÃ© â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
def iter_raw_samples(lang: str, split: str,
                     max_audio_s: float = None):
    """Yields (audio_array, transcript, lang) pour n'importe quelle langue."""
    if max_audio_s is None:
        max_audio_s = CONFIG["max_audio_s"]
    if lang == "swa":
        yield from iter_swa_samples(split, max_audio_s)
    elif lang == "som_mog":
        yield from iter_som_mog_samples(split, max_audio_s)
    else:
        yield from _iter_parquet_lang(lang, split, max_audio_s)

print("âœ“ iter_raw_samples dÃ©fini")

# ===== cell 11 =====
# â”€â”€ Cellule 9a : PAS de Google Drive sur Scaleway â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# google.colab n'existe pas ici. Les donnÃ©es sont sur le disque local /data.
import os
os.makedirs(CONFIG['drive_data_dir'], exist_ok=True)
print('âœ“ Scaleway : dossier local', CONFIG['drive_data_dir'])

# ===== cell 13 =====
# â”€â”€ Cellule 11 : Construire et sauvegarder le vocabulaire â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
import json
from transformers import Wav2Vec2CTCTokenizer, Wav2Vec2FeatureExtractor, Wav2Vec2Processor

def build_vocab() -> dict:
    chars = set()
    for lc in LANG_CHARS.values():
        chars.update(lc)
    chars.discard(" ")
    vocab = {c: i for i, c in enumerate(sorted(chars))}
    vocab["|"]     = len(vocab)   # dÃ©limiteur de mots
    vocab["[UNK]"] = len(vocab)
    vocab["[PAD]"] = len(vocab)
    return vocab

vocab = build_vocab()
vocab_path = os.path.join(CONFIG["output_dir"], "vocab.json")
with open(vocab_path, "w") as f:
    json.dump(vocab, f)

print(f"Vocabulaire : {len(vocab)} tokens")
print(f"SauvegardÃ©  : {vocab_path}")

# ===== cell 14 =====
# â”€â”€ Cellule 12 : Processor (w2v-bert-2.0 = mel-spectrogram, PAS waveform brut) â”€â”€
from transformers import (Wav2Vec2CTCTokenizer, SeamlessM4TFeatureExtractor,
                          Wav2Vec2BertProcessor)

# Si reprise d'un checkpoint deja fine-tune (start_revision != main), charger SON
# processor exact ; sinon construire tokenizer caracteres + feature extractor mel.
if CONFIG["start_revision"] != "main":
    processor = Wav2Vec2BertProcessor.from_pretrained(
        CONFIG["hub_model_id"], revision=CONFIG["start_revision"],
        token=CONFIG["hf_token"])
    tokenizer = processor.tokenizer
    print(f"\u2713 Processor repris depuis {CONFIG['hub_model_id']}@{CONFIG['start_revision']} "
          f"({len(tokenizer)} tokens)")
else:
    tokenizer = Wav2Vec2CTCTokenizer(
        vocab_path, unk_token="[UNK]", pad_token="[PAD]", word_delimiter_token="|")
    # Le feature extractor mel officiel de w2v-bert-2.0 (80 mel x stride 2 = 160 dim)
    feature_extractor = SeamlessM4TFeatureExtractor.from_pretrained(CONFIG["base_model"])
    processor = Wav2Vec2BertProcessor(
        feature_extractor=feature_extractor, tokenizer=tokenizer)

processor.save_pretrained(CONFIG["output_dir"])
print(f"\u2713 Processor sauvegarde dans {CONFIG['output_dir']}")
print(f"  Vocab size : {len(tokenizer)}")

# ===== cell 15 =====
# â”€â”€ Cellule 13 : IterableDataset avec shuffle (w2v-bert = input_features) â”€â”€â”€â”€â”€
import torch
from dataclasses import dataclass
from typing import Union

class AfriVoicesDataset(torch.utils.data.IterableDataset):
    def __init__(self, langs, split, processor,
                 shuffle_buffer=3000, seed=42,
                 max_per_lang=None, max_audio_s=20.0, lang_weights=None):
        self.langs          = langs
        self.split          = split
        self.processor      = processor
        self.shuffle_buffer = shuffle_buffer
        self.seed           = seed
        self.max_per_lang   = max_per_lang
        self.max_audio_s    = max_audio_s
        self.lang_weights   = lang_weights or {}

    def _base_iter(self):
        # Entrelacement round-robin pondere (kln/mas sur-echantillonnes) + swahili
        # a 25s. w2v-bert : le feature extractor produit des mel-spectrogrammes
        # (input_features [T, 160]) a ~50Hz, PAS du waveform brut. La contrainte
        # CTC devient len(labels) < T (nb de frames), sans division par 320.
        gens    = {lang: iter_raw_samples(
                        lang, self.split,
                        25.0 if lang == "swa" else self.max_audio_s)
                   for lang in self.langs}
        counts  = {lang: 0 for lang in self.langs}
        active  = list(self.langs)
        while active:
            for lang in list(active):
                weight = self.lang_weights.get(lang, 1)
                for _ in range(weight):
                    if lang not in active:
                        break
                    try:
                        arr, ref, l = next(gens[lang])
                    except StopIteration:
                        active.remove(lang)
                        break
                    if self.max_per_lang and counts[lang] >= self.max_per_lang:
                        active.remove(lang)
                        break
                    inp = self.processor.feature_extractor(
                        arr, sampling_rate=SAMPLE_RATE, return_tensors="np")
                    feats = inp.input_features[0]   # [T, 160]
                    labels = self.processor.tokenizer(ref).input_ids
                    if not labels:
                        continue
                    if len(labels) >= len(feats):   # frames insuffisants pour la CTC
                        continue
                    counts[lang] += 1
                    yield {
                        "input_features": feats,
                        "labels": np.array(labels, dtype=np.int64),
                        "lang": lang,
                    }

    def _shuffle(self, gen):
        import random
        rng = random.Random(self.seed)
        buf = []
        for item in gen:
            buf.append(item)
            if len(buf) >= self.shuffle_buffer:
                idx = rng.randrange(len(buf))
                yield buf[idx]
                buf[idx] = buf[-1]
                buf.pop()
        rng.shuffle(buf)
        yield from buf

    def __iter__(self):
        yield from self._shuffle(self._base_iter())

print("\u2713 AfriVoicesDataset defini (w2v-bert input_features, round-robin pondere)")

# ===== cell 16 =====
# â”€â”€ Cellule 14 : DataCollator CTC (w2v-bert = input_features) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
@dataclass
class DataCollatorCTC:
    processor: object
    padding: Union[bool, str] = True

    def __call__(self, features):
        # pad les mel-spectrogrammes (input_features) -> produit aussi attention_mask
        batch = self.processor.feature_extractor.pad(
            [{"input_features": f["input_features"]} for f in features],
            padding=self.padding, return_tensors="pt")
        lb = self.processor.tokenizer.pad(
            [{"input_ids": f["labels"]} for f in features],
            padding=self.padding, return_tensors="pt")
        batch["labels"] = lb["input_ids"].masked_fill(
            lb.attention_mask.ne(1), -100)
        return batch

print("\u2713 DataCollatorCTC defini (input_features)")

# ===== cell 17 =====
# â”€â”€ Cellule 15 : compute_metrics â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from jiwer import wer as compute_wer

def preprocess_logits_for_metrics(logits, labels):
    # Reduit les logits (float, [batch, T, vocab]) en ids (int, [batch, T]) AVANT
    # que le Trainer ne concatene/pad tout le dev set en un seul tableau. Sans
    # ca, compute_metrics recoit un pred.predictions padde en float avec -100
    # (valeur de remplissage HF par defaut) sur les positions au-dela de la longueur
    # reelle de chaque exemple -- np.argmax sur ces frames de remplissage decode
    # n'importe quel caractere (souvent pas blank), gonflant artificiellement le WER
    # meme quand le modele predit correctement (constate : WER=0.9999 affiche alors
    # que les predictions manuelles, exemple par exemple, etaient bonnes).
    return logits.argmax(dim=-1)

def make_compute_metrics(proc, dev_langs=None):
    # dev_langs : liste des codes langue, un par exemple de dev_ds_cached, dans le
    # MEME ordre que le dataset (le Trainer n'utilise pas de shuffle en eval, donc
    # l'ordre est stable). Permet de calculer le WER PAR LANGUE puis la moyenne
    # non ponderee -- exactement la formule officielle Kaggle -- au lieu d'une WER
    # globale poolee (jiwer sur tout mÃ©langÃ©) qui sous-pondere les langues a faible
    # volume de mots (constate : WER poolee locale 0.43 vs score Kaggle reel 0.57).
    def compute_metrics(pred):
        # pred.predictions contient deja des ids (argmax fait dans
        # preprocess_logits_for_metrics), paddes a -100 par le Trainer pour
        # les exemples plus courts que le plus long de tout le dev set. -100 n'est
        # pas un id de vocabulaire valide -> le remplacer par pad_token_id (blank)
        # qui est TOUJOURS retire au decode, peu importe group_tokens.
        pred_ids = pred.predictions
        pred_ids = np.where(pred_ids == -100, proc.tokenizer.pad_token_id, pred_ids)
        pred_str = proc.tokenizer.batch_decode(pred_ids, group_tokens=True)
        # PAS de normalize() ici : le tokenizer decode produit dÃ©jÃ  les bons chars
        # (normalize("swa") supprimait Ä©/Å© des prÃ©dictions Kikuyu â†’ WER faux)
        label_ids = pred.label_ids.copy()
        label_ids[label_ids == -100] = proc.tokenizer.pad_token_id
        label_str = proc.tokenizer.batch_decode(
            label_ids, group_tokens=False)

        if dev_langs is not None and len(dev_langs) == len(pred_str):
            by_lang = {}
            for lang, ref, hyp in zip(dev_langs, label_str, pred_str):
                refs, hyps = by_lang.setdefault(lang, ([], []))
                refs.append(ref)
                hyps.append(hyp)
            per_lang_wer = {}
            for lang, (refs, hyps) in by_lang.items():
                try:
                    per_lang_wer[lang] = compute_wer(refs, hyps)
                except Exception:
                    pass
            w = sum(per_lang_wer.values()) / len(per_lang_wer) if per_lang_wer else 1.0
            result = {"wer": round(w, 4)}
            for lang, lw in per_lang_wer.items():
                result[f"wer_{lang}"] = round(lw, 4)
            return result
        else:
            w = compute_wer(label_str, pred_str)
            return {"wer": round(w, 4)}
    return compute_metrics

print("âœ“ compute_metrics dÃ©fini (WER par langue puis moyenne, comme Kaggle)")

# ===== cell 18 =====
# â”€â”€ Cellule 16 : Callbacks (EMA + Unfreeze + Hub push) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from transformers import TrainerCallback
from huggingface_hub import HfApi
import shutil


class EMACallback(TrainerCallback):
    """
    Exponential Moving Average des poids entraÃ®nables.
    Les checkpoints poussÃ©s sur le Hub contiennent les poids EMA (plus stables).
    """
    def __init__(self, decay: float = 0.9999):
        self.decay        = decay
        self.shadow       = {}
        self._backup      = {}
        self._initialized = False

    def _init(self, model):
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.detach().clone()
        self._initialized = True

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if model is not None:
            self._init(model)

    def on_step_end(self, args, state, control, model=None, **kwargs):
        if not self._initialized and model is not None:
            self._init(model)
        # Warmup EMA : adapte vite au dÃ©but, stabilise ensuite
        step  = state.global_step
        decay = min(self.decay, (1 + step) / (10 + step))
        for name, param in model.named_parameters():
            if param.requires_grad:
                if name not in self.shadow:
                    # Param nouvellement dÃ©gelÃ© (ex: feature encoder Ã  step 4000)
                    self.shadow[name] = param.data.detach().clone()
                else:
                    self.shadow[name].mul_(decay).add_(
                        param.data.detach(), alpha=1.0 - decay)

    def apply_shadow(self, model):
        """Remplace les poids du modÃ¨le par les poids EMA."""
        self._backup = {}
        for name, param in model.named_parameters():
            if param.requires_grad and name in self.shadow:
                self._backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self, model):
        """Restaure les poids d'entraÃ®nement aprÃ¨s une sauvegarde EMA."""
        for name, param in model.named_parameters():
            if param.requires_grad and name in self._backup:
                param.data.copy_(self._backup[name])
        self._backup = {}


class UnfreezeBackboneCallback(TrainerCallback):
    """DÃ©gÃ¨le le feature encoder (CNN) aprÃ¨s unfreeze_step steps."""
    def __init__(self, unfreeze_step: int):
        self.unfreeze_step = unfreeze_step
        self._unfrozen     = False

    def on_step_begin(self, args, state, control, model=None, **kwargs):
        if not self._unfrozen and state.global_step >= self.unfreeze_step:
            for param in model.wav2vec2.feature_extractor.parameters():
                param.requires_grad = True
            self._unfrozen = True
            print(f"\n[Unfreeze] Backbone dÃ©gelÃ© Ã  step {state.global_step}", flush=True)


class HubCheckpointCallback(TrainerCallback):
    """Push vers HF Hub. Sauvegarde les poids EMA si disponibles."""
    def __init__(self, processor, repo_id, token, run_name,
                 ema_callback: EMACallback = None):
        self.processor = processor
        self.repo_id   = repo_id
        self.token     = token
        self.run_name  = run_name
        self.ema       = ema_callback
        self.api       = HfApi()
        self.best_wer  = float("inf")
        self.best_step = -1

    def on_evaluate(self, args, state, control,
                    metrics=None, model=None, **kwargs):
        if not state.is_world_process_zero or model is None:
            return
        wer  = (metrics or {}).get("eval_wer", 1.0)
        step = state.global_step
        if wer < self.best_wer:
            self.best_wer  = wer
            self.best_step = step

        save_dir = f"/content/ckpt_push_{step}"
        os.makedirs(save_dir, exist_ok=True)
        branch  = f"{self.run_name}-step-{step}"
        use_ema = self.ema is not None and self.ema._initialized
        tag     = " [EMA]" if use_ema else ""
        print(f"\n[Hub] Push {branch}{tag} (WER={wer:.4f})...", flush=True)
        try:
            if use_ema:
                self.ema.apply_shadow(model)
            model.save_pretrained(save_dir)
            self.processor.save_pretrained(save_dir)
            if use_ema:
                self.ema.restore(model)

            try:
                self.api.create_branch(
                    self.repo_id, branch=branch, token=self.token,
                    repo_type="model", exist_ok=True)
            except: pass
            self.api.upload_folder(
                folder_path=save_dir, repo_id=self.repo_id,
                repo_type="model", token=self.token, revision=branch,
                commit_message=f"{self.run_name}-step={step}-wer={wer:.4f}{tag}",
                ignore_patterns=["*.lock", "*.bin"],
            )
            print(f"[Hub] {branch} WER={wer:.4f} âœ“  "
                  f"(best: step={self.best_step} WER={self.best_wer:.4f})", flush=True)
        except Exception as e:
            print(f"[Hub] ERREUR: {e}", flush=True)
        finally:
            shutil.rmtree(save_dir, ignore_errors=True)

print("âœ“ Callbacks dÃ©finis (EMA + Unfreeze + HubPush)")

# ===== cell 19 =====
# â”€â”€ Cellule 17 : Charger le modele w2v-bert-2.0 (auto-reprise) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
import re, transformers
from transformers import Wav2Vec2BertForCTC
from huggingface_hub import HfApi

transformers.set_seed(CONFIG["seed"])

def find_latest_hub_checkpoint(repo_id, run_name, token):
    try:
        refs = HfApi().list_repo_refs(repo_id, repo_type="model", token=token)
        pattern = re.compile(rf"^{re.escape(run_name)}-step-(\d+)$")
        steps = [(int(m.group(1)), b.name)
                 for b in refs.branches
                 if (m := pattern.match(b.name))]
        if steps:
            return max(steps, key=lambda x: x[0])
    except Exception as e:
        print(f"[Resume] Impossible de lister les branches : {e}")
    return None

latest = find_latest_hub_checkpoint(
    CONFIG["hub_model_id"], CONFIG["run_name"], CONFIG["hf_token"])

if latest:
    resume_step, resume_branch = latest
    print(f"[Resume] Checkpoint trouve : {resume_branch} (step {resume_step})")
    load_from, load_rev = CONFIG["hub_model_id"], resume_branch
else:
    print("[Resume] Aucun checkpoint -> cold-start depuis facebook/w2v-bert-2.0")
    load_from, load_rev = CONFIG["base_model"], CONFIG["start_revision"]

model = Wav2Vec2BertForCTC.from_pretrained(
    load_from,
    token                   = CONFIG["hf_token"],
    revision                = load_rev,
    attention_dropout       = CONFIG["dropout"],
    hidden_dropout          = CONFIG["dropout"],
    feat_proj_dropout       = CONFIG["dropout"],
    layerdrop               = CONFIG["layerdrop"],
    ctc_loss_reduction      = "mean",
    ctc_zero_infinity       = True,
    pad_token_id            = processor.tokenizer.pad_token_id,
    vocab_size              = len(processor.tokenizer),
    ignore_mismatched_sizes = True,
    add_adapter             = False,
)

# w2v-bert n'a PAS de feature encoder CNN a geler (contrairement a MMS) :
# son entree est deja un mel-spectrogramme. Pas de freeze_feature_encoder().
model.gradient_checkpointing_enable()

total   = sum(p.numel() for p in model.parameters())
train_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"Charge depuis  : {load_from} @ {load_rev}")
print(f"Params totaux  : {total:,}")
print(f"Params entrain.: {train_p:,}")
print(f"ctc_zero_infinity : True | layerdrop : {CONFIG['layerdrop']}")

# ===== cell 20 =====
# â”€â”€ Cellule 18 : Construire train + dev datasets â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# kln/mas/som tirent la moyenne Kaggle vers le haut (WER 0.44-0.54) malgrÃ© un
# volume de donnÃ©es comparable ou supÃ©rieur Ã  kik/luo/swa (WER 0.17-0.27) ->
# sur-Ã©chantillonner ces 3 langues faibles pendant la suite de l'entraÃ®nement.
LANG_WEIGHTS = {"kln": 4, "mas": 4, "som": 2}  # kln/mas renforces (pires), som reduit (deja ameliore)

train_ds = AfriVoicesDataset(
    TRAIN_LANGS, "train", processor,
    shuffle_buffer=3000,
    seed=CONFIG["seed"],
    max_per_lang=None,               # TOUT le dataset
    max_audio_s=CONFIG["max_audio_s"],
    lang_weights=LANG_WEIGHTS,
)

dev_ds = AfriVoicesDataset(
    EVAL_LANGS, "dev", processor,
    shuffle_buffer=0,
    seed=CONFIG["seed"],
    max_per_lang=CONFIG["eval_per_lang"],  # 2000/langue pour les evals pÃ©riodiques
    max_audio_s=CONFIG["max_audio_s"],
    # PAS de lang_weights ici : le dev doit rester reprÃ©sentatif de la vraie
    # distribution pour que le WER mesurÃ© reste comparable/fiable.
)

print(f"Train : tout le dataset ({len(TRAIN_LANGS)} sources), poids {LANG_WEIGHTS}")
print(f"Dev   : {CONFIG['eval_per_lang']} exemples/langue Ã— {len(EVAL_LANGS)} langues "
      f"= {CONFIG['eval_per_lang'] * len(EVAL_LANGS):,} exemples")

# ===== cell 21 =====
# â”€â”€ Cellule 18b : PrÃ©-cache du dev set sur disque â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
# MatÃ©rialise dev_ds UNE SEULE FOIS â†’ eval lit depuis le disque local.
# Plus aucun tÃ©lÃ©chargement HF pendant l'entraÃ®nement â†’ plus de freeze au step 1000.

import os, torch

DEV_PT_PATH = os.path.join(CONFIG["output_dir"], "dev_cache.pt")

class _ListDataset(torch.utils.data.Dataset):
    def __init__(self, items): self.items = items
    def __len__(self):         return len(self.items)
    def __getitem__(self, i):  return self.items[i]

if os.path.exists(DEV_PT_PATH):
    print(f"[Dev cache] Chargement depuis disqueâ€¦")
    dev_items = torch.load(DEV_PT_PATH, weights_only=False)
else:
    print("[Dev cache] TÃ©lÃ©chargement + matÃ©rialisation (1 seule fois)â€¦")
    dev_items = list(dev_ds)   # itÃ¨re tout le dev set
    torch.save(dev_items, DEV_PT_PATH)
    print(f"  SauvegardÃ© : {DEV_PT_PATH}")

dev_ds_cached = _ListDataset(dev_items)
print(f"âœ“ Dev set : {len(dev_ds_cached)} exemples en cache local")

# ===== cell 22 =====
# â”€â”€ Cellule 19 : TrainingArguments â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from transformers import TrainingArguments, Trainer

args = TrainingArguments(
    output_dir                  = CONFIG["output_dir"],
    per_device_train_batch_size = CONFIG["batch_size"],
    gradient_accumulation_steps = CONFIG["grad_accum"],
    eval_strategy               = "steps",
    max_steps                   = CONFIG["max_steps"],
    bf16                        = True,
    save_steps                  = CONFIG["save_steps"],
    eval_steps                  = CONFIG["eval_steps"],
    logging_steps               = 200,
    learning_rate               = CONFIG["learning_rate"],
    warmup_steps                = CONFIG["warmup_steps"],
    max_grad_norm               = CONFIG["max_grad_norm"],
    lr_scheduler_type           = "cosine",
    save_total_limit            = 3,  # 1 To dispo sur Drive -> garder plusieurs ckpt de repli
    load_best_model_at_end      = False,   # IterableDataset incompatible avec True
    ignore_data_skip             = True,   # evite de rejouer tous les steps deja faits
                                            # au resume (IterableDataset = replay couteux,
                                            # cf. blocage observe apres reprise step 2000)
    dataloader_num_workers      = 0,
    report_to                   = "none",
    seed                        = CONFIG["seed"],
)

print(f"âœ“ TrainingArguments configurÃ©s")
print(f"  Steps         : {CONFIG['max_steps']}")
print(f"  LR            : {CONFIG['learning_rate']}")
print(f"  Batch effectif: {CONFIG['batch_size'] * CONFIG['grad_accum']}")
print(f"  Scheduler     : cosine")
print(f"  load_best_model_at_end : False (meilleur ckpt chargÃ© depuis HF aprÃ¨s train)")

# ===== cell 23 =====
# â”€â”€ Cellule 20 : Lancer l'entraÃ®nement â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
dev_langs = [item["lang"] for item in dev_ds_cached.items]  # pour WER macro par langue
ema_cb      = EMACallback(decay=0.9999)
unfreeze_cb = UnfreezeBackboneCallback(unfreeze_step=CONFIG["unfreeze_step"])
hub_cb      = HubCheckpointCallback(
    processor, CONFIG["hub_model_id"],
    CONFIG["hf_write_token"], CONFIG["run_name"],
    ema_callback=ema_cb,
)

trainer = Trainer(
    model           = model,
    args            = args,
    train_dataset   = train_ds,
    eval_dataset    = dev_ds_cached,
    data_collator   = DataCollatorCTC(processor=processor),
    compute_metrics = make_compute_metrics(processor, dev_langs),
    preprocess_logits_for_metrics = preprocess_logits_for_metrics,
    callbacks       = [ema_cb, unfreeze_cb, hub_cb],
)

print(f"=== Lancement {CONFIG['run_name'].upper()} : 0 â†’ {CONFIG['max_steps']} steps ===")
print(f"    Base model         : {CONFIG['base_model']}")
print(f"    EMA decay          : 0.9999")
print(f"    SpecAugment        : activÃ©")
print(f"    ctc_zero_infinity  : True")
print(f"    Unfreeze backbone  : step {CONFIG['unfreeze_step']}")
import glob as _glob
_ckpts = sorted(
    _glob.glob(os.path.join(CONFIG["output_dir"], "checkpoint-*")),
    key=lambda p: int(p.rsplit("-", 1)[-1])
)
_resume_ckpt = _ckpts[-1] if _ckpts else None
if _resume_ckpt:
    print(f"[Resume] Reprise EXACTE (optimiseur+scheduler+step) depuis {_resume_ckpt}")
else:
    print("[Resume] Aucun checkpoint Trainer local -> dÃ©marrage step 0")
trainer.train(resume_from_checkpoint=_resume_ckpt)

# Charger le meilleur checkpoint EMA depuis HF (load_best_model_at_end=False)
from transformers import Wav2Vec2ForCTC as _W2V2
if hub_cb.best_step > 0:
    best_branch = f"{CONFIG['run_name']}-step-{hub_cb.best_step}"
    print(f"\nChargement meilleur checkpoint : {best_branch} (WER={hub_cb.best_wer:.4f})")
    best_model = _W2V2.from_pretrained(
        CONFIG["hub_model_id"], revision=best_branch,
        token=CONFIG["hf_token"], ignore_mismatched_sizes=True)
    best_model.save_pretrained(CONFIG["output_dir"])
else:
    trainer.save_model(CONFIG["output_dir"])

processor.save_pretrained(CONFIG["output_dir"])
print(f"\nâœ“ EntraÃ®nement terminÃ©")
print(f"  Meilleur checkpoint : step={hub_cb.best_step}, WER={hub_cb.best_wer:.4f}")
print(f"  ModÃ¨le sauvegardÃ©   : {CONFIG['output_dir']}")
