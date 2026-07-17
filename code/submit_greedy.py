# -*- coding: utf-8 -*-
# submit_wbertcur.py â€” compass audio-long + KenLM 2-gram pour un checkpoint wbertcur
# Usage: REV=wbertcur-step-12000 NPL=100 WINDOW_S=45 python3 compass_wbertcur.py
import os

# ===== data cell 3 =====
# â”€â”€ Cellule 2 : Configuration centrale (seul endroit Ã  modifier entre runs) â”€â”€â”€
import os, torch

CONFIG = {
    # â”€â”€ IdentitÃ© du run
    "run_name":     "wbert60h",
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
    "max_audio_s":     60.0,
    "max_audio_inf_s": 60.0,

    # â”€â”€ Validation pÃ©riodique
    "eval_per_lang":  2_000,
    "eval_steps":     1000,  # suivi rapproche pour detecter toute derive plus vite
    "save_steps":     1000,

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

# ===== data cell 4 =====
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

# ===== data cell 5 =====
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

# ===== data cell 6 =====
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

# ===== data cell 7 =====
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

# ===== data cell 8 =====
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

# ===== data cell 9 =====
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

# ===== data cell 10 =====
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

# ===== compute_wer =====
# â”€â”€ compute_wer (jiwer) â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€
from jiwer import wer as compute_wer
print('âœ“ compute_wer prÃªt')

# ===== KenLM binaires =====
# â”€â”€ Compiler les binaires KenLM CLI (lmplz, build_binary) â€” 0 GPU â”€â”€â”€â”€â”€â”€â”€â”€
import subprocess, shutil, os
if os.environ.get("GREEDY", "0") == "1":
    print('GREEDY : KenLM CLI non requis (skip compilation)')
elif shutil.which('lmplz') is None or shutil.which('build_binary') is None:
    print('Compilation KenLM CLI (2-3 min)...')
    subprocess.run('apt-get update -qq', shell=True)
    subprocess.run('apt-get install -y -q libboost-all-dev libeigen3-dev cmake build-essential', shell=True, check=True)
    subprocess.run('wget -q -O - https://kheafield.com/code/kenlm.tar.gz | tar xz -C /root', shell=True, check=True)
    subprocess.run('mkdir -p /root/kenlm/build && cd /root/kenlm/build && cmake .. && make -j4', shell=True, check=True)
    os.environ['PATH'] += ':/root/kenlm/build/bin'
    assert shutil.which('lmplz'), 'Compilation KenLM Ã©chouÃ©e'
    print('âœ… binaires KenLM compilÃ©s')
else:
    print('âœ… binaires KenLM dÃ©jÃ  disponibles')

# ===== Corpus LM (direct parquets) =====
# â”€â”€ Corpus LM de base : texte lu DIRECTEMENT des parquets (0 GPU, rapide) â”€
# Reconstruit lm_v3/train_<lang>.txt si absent (pas de dÃ©codage audio).
import pyarrow.parquet as pq, glob, os
LM_DIR = os.path.join(CONFIG['drive_data_dir'], 'lm_v3')
os.makedirs(LM_DIR, exist_ok=True)

def _extract(lang, folder, cols_try, split_prefix=None):
    out = os.path.join(LM_DIR, f'train_{lang}.txt')
    if os.path.exists(out) and os.path.getsize(out) > 1000:
        n = sum(1 for _ in open(out, encoding='utf-8'))
        print(f'{lang}: corpus dÃ©jÃ  prÃ©sent ({n:,} lignes)'); return
    d = os.path.join(CONFIG['drive_data_dir'], folder)
    sents = set()
    for fp in sorted(glob.glob(os.path.join(d, '*.parquet'))):
        if split_prefix and not os.path.basename(fp).startswith(split_prefix):
            continue
        try:
            pf = pq.ParquetFile(fp)
            cols = [c for c in cols_try if c in pf.schema.names]
            if not cols: continue
            for b in pf.iter_batches(batch_size=1000, columns=cols):
                for v in b.to_pydict()[cols[0]]:
                    if isinstance(v, str):
                        t = normalize(v, lang)
                        if t: sents.add(t)
        except Exception as e:
            print(f'  ! {os.path.basename(fp)}: {e}')
    open(out, 'w', encoding='utf-8').write('\n'.join(sents) + '\n')
    print(f'{lang}: {len(sents):,} phrases -> {out}')

if os.environ.get("GREEDY", "0") != "1":
    for lang in ['kik','luo','kln','mas','som']:
        _extract(lang, os.path.join(lang, 'train'), ('transcription','actualSentence'))
    _extract('swa', 'swh', ('text',), split_prefix='train')
    print('âœ… Corpus LM de base prÃªt')
else:
    print('GREEDY : corpus LM non requis (skip)')

# ===== PARAMS =====
REV      = os.environ.get("REV", "wbertcur-step-12000")   # checkpoint HF a evaluer
NPL      = int(os.environ.get("NPL", "100"))               # exemples/langue
WINDOW_S = float(os.environ.get("WINDOW_S", "45"))         # fenetre glissante (45 pour ckpt<=45s)
LM_SUFFIX = os.environ.get("LM_SUFFIX", "_2gram")          # _2gram (base) ou _final_4gram (web)
GREEDY   = os.environ.get("GREEDY", "0") == "1"            # 1 = argmax CTC brut, SANS KenLM
ALPHA = float(os.environ.get("ALPHA", "0.5")); BETA = float(os.environ.get("BETA", "1.0"))
import json as _json; AB = _json.loads(os.environ.get("AB", "{}"))  # {"kik":[a,b],...} A4
CONFIG["lm_dir"] = os.path.join(CONFIG["drive_data_dir"], "lm_v3")
CONFIG["max_audio_inf_s"] = WINDOW_S
os.makedirs(CONFIG["lm_dir"], exist_ok=True)
print(f"[compass] REV={REV} | NPL={NPL} | fenetre={WINDOW_S}s")

# ===== KenLM 2-gram (si absents) =====
import subprocess as _sp
for lang in ([] if GREEDY else EVAL_LANGS):
    txt  = os.path.join(CONFIG["lm_dir"], f"train_{lang}.txt")
    binp = os.path.join(CONFIG["lm_dir"], f"{lang}_2gram.binary")
    if os.path.exists(binp): print(f"[{lang}] 2-gram present"); continue
    if not os.path.exists(txt): print(f"[{lang}] pas de corpus !"); continue
    arpa = os.path.join(CONFIG["lm_dir"], f"{lang}_2gram.arpa")
    r = _sp.run(f"lmplz -o 2 --text {txt} --arpa {arpa} --discount_fallback", shell=True, capture_output=True, text=True)
    if r.returncode != 0: print(f"[{lang}] lmplz err:", r.stderr[-150:]); continue
    r = _sp.run(f"build_binary {arpa} {binp}", shell=True, capture_output=True, text=True)
    print(f"[{lang}] 2-gram {'OK' if r.returncode==0 else 'ERR'}")

# ===== Modele + decodeurs =====
import pyctcdecode, logging
logging.getLogger("pyctcdecode").setLevel(logging.ERROR)
from transformers import Wav2Vec2BertForCTC, Wav2Vec2BertProcessor
model_inf = Wav2Vec2BertForCTC.from_pretrained(CONFIG["hub_model_id"], revision=REV, token=CONFIG["hf_token"]).to(DEVICE)
model_inf.eval()
proc_inf = Wav2Vec2BertProcessor.from_pretrained(CONFIG["hub_model_id"], revision=REV, token=CONFIG["hf_token"])
print(f"modele charge : {CONFIG['hub_model_id']}@{REV}")
vocab_dict = proc_inf.tokenizer.get_vocab()
vocab_list = [tok for tok, idx in sorted(vocab_dict.items(), key=lambda x: x[1])]  # CRITIQUE: tri par indice

def load_unigrams(lang):
    for name in (f"train_{lang}_big.txt", f"train_{lang}.txt"):
        p = os.path.join(CONFIG["lm_dir"], name)
        if os.path.exists(p):
            w = set()
            for line in open(p, encoding="utf-8"): w.update(line.strip().split())
            return list(w)
    return None

def build_decoder(lang):
    if GREEDY:
        print(f"  [{lang}] GREEDY (argmax CTC, sans KenLM)")
        return None
    lm = os.path.join(CONFIG["lm_dir"], f"{lang}{LM_SUFFIX}.binary")
    if not os.path.exists(lm): lm = os.path.join(CONFIG["lm_dir"], f"{lang}_2gram.binary")
    if not os.path.exists(lm): print(f"  [{lang}] greedy fallback"); return None
    a, b = AB.get(lang, (ALPHA, BETA))
    print(f"  [{lang}] LM = {os.path.basename(lm)} | alpha={a} beta={b}")
    return pyctcdecode.build_ctcdecoder(vocab_list, kenlm_model_path=lm,
                                        unigrams=load_unigrams(lang), alpha=a, beta=b)

DECODERS = {lang: build_decoder(lang) for lang in EVAL_LANGS}
ENSEMBLE_MODELS = []

# â”€â”€ Cellule 24 : transcribe() â€” beam search + fenetre glissante (w2v-bert) â”€â”€â”€
@torch.no_grad()
def transcribe(audio: np.ndarray, lang: str, beam_width: int = 100) -> str:
    window_s    = CONFIG["max_audio_inf_s"]
    overlap_s   = 1.0
    win_samples = int(window_s  * SAMPLE_RATE)
    ovl_samples = int(overlap_s * SAMPLE_RATE)
    min_seg_samples = int(0.5 * SAMPLE_RATE)  # ignore les residus < 0.5s (bug "aaaa")

    if len(audio) <= win_samples:
        segments = [audio]
    else:
        segments, start = [], 0
        while start < len(audio):
            end = min(start + win_samples, len(audio))
            if end - start >= min_seg_samples:
                segments.append(audio[start:end])
            start += win_samples - ovl_samples

    all_models = [m for _, m in ENSEMBLE_MODELS] if ENSEMBLE_MODELS else [model_inf]
    decoder    = DECODERS.get(lang)
    parts      = []

    for seg in segments:
        inputs = proc_inf.feature_extractor(
            seg, sampling_rate=SAMPLE_RATE, return_tensors="pt")
        input_features = inputs.input_features.to(DEVICE)

        logits_sum = None
        for m in all_models:
            logits = m(input_features).logits.cpu().numpy()[0]
            logits_sum = logits if logits_sum is None else logits_sum + logits
        avg_logits = logits_sum / len(all_models)

        if decoder is not None:
            text = decoder.decode(avg_logits, beam_width=beam_width)
        else:
            pred_ids = np.argmax(avg_logits, axis=-1).tolist()
            text = proc_inf.tokenizer.decode(pred_ids, group_tokens=True)

        text = normalize(text, lang)
        parts.append(text)

    return " ".join(p for p in parts if p).strip()

n_models = len(ENSEMBLE_MODELS) if ENSEMBLE_MODELS else 1
print(f"\u2713 transcribe() pret â€” {n_models} modele(s)")

# ===== SOUMISSION : test set Kaggle -> CSV =====
import re, glob
import pandas as pd
import pyarrow.parquet as pq

def clean_submission_text(text, lang):
    if not isinstance(text, str): return ""
    text = re.sub(r'\b(\w)\b( \1\b){3,}', ' ', text)   # artefacts CTC "a a a a"
    text = re.sub(r'\s+', ' ', text).strip()
    return normalize(text, lang)

# --- localiser le test set : dossier local (TEST_DIR) sinon kagglehub ---
TEST_DIR = os.environ.get("TEST_DIR", "").strip()
if TEST_DIR and os.path.isdir(TEST_DIR):
    test_path = TEST_DIR
    print(f">>> Test set LOCAL : {test_path}", flush=True)
else:
    import kagglehub
    print(">>> Telechargement test set (digitalumuganda/anv-test-data-nt)...", flush=True)
    test_path = kagglehub.dataset_download("digitalumuganda/anv-test-data-nt")
    print(f">>> Telecharge : {test_path}", flush=True)
test_parquets = sorted(glob.glob(os.path.join(test_path, "**/*.parquet"), recursive=True))
print(f"Test set : {test_path} | {len(test_parquets)} parquets", flush=True)
assert test_parquets, "Aucun parquet dans le test set"

# --- boucle d'inference : REPRENABLE + timeout par clip + sauvegarde incrementale ---
import signal
_TAG      = "_greedy" if GREEDY else ""
PARTIAL   = f"/scratch/partial_{REV.replace('/','_')}{_TAG}.csv"
SKIP_FILE = "/scratch/skip_ids.txt"
CUR_FILE  = "/scratch/current_clip.txt"
CLIP_TIMEOUT = int(os.environ.get("CLIP_TIMEOUT", "30"))

results, errors, done_ids = [], [], set()
if os.path.exists(PARTIAL):
    try:
        _p = pd.read_csv(PARTIAL, dtype=str, keep_default_na=False)
        results = _p.to_dict("records"); done_ids = set(_p["id"].astype(str))
        print(f">>> REPRISE : {len(done_ids)} clips deja faits", flush=True)
    except Exception as e:
        print("  (partiel illisible, on repart de zero:", e, ")", flush=True)
skip_ids = set(l.strip() for l in open(SKIP_FILE)) if os.path.exists(SKIP_FILE) else set()
if skip_ids:
    print(f">>> {len(skip_ids)} clips a SAUTER (skip list)", flush=True)

class _TO(Exception): pass
def _al(s, f): raise _TO()
signal.signal(signal.SIGALRM, _al)

for pp in test_parquets:
    try:
        for batch in pq.ParquetFile(pp).iter_batches(batch_size=50):
            for row in batch.to_pandas().itertuples(index=False):
                file_id = str(row.id); lang = str(row.language)
                if file_id in done_ids:
                    continue
                if file_id in skip_ids:
                    results.append({"id": file_id, "language": lang, "transcription": ""})
                    done_ids.add(file_id); continue
                try:
                    open(CUR_FILE, "w").write(file_id)     # trace du clip en cours (pour skip si hang)
                except Exception:
                    pass
                try:
                    signal.alarm(CLIP_TIMEOUT)
                    arr = decode_audio(row.audio)
                    if arr is None: raise ValueError("decode_audio None")
                    text = transcribe(arr, lang, beam_width=100)
                    signal.alarm(0)
                except _TO:
                    signal.alarm(0); errors.append(file_id); text = ""
                    print(f"  [TIMEOUT] clip {file_id} ({lang}) saute", flush=True)
                except Exception:
                    signal.alarm(0); errors.append(file_id); text = ""
                results.append({"id": file_id, "language": lang, "transcription": text})
                done_ids.add(file_id)
                if len(results) % 200 == 0:
                    pd.DataFrame(results).to_csv(PARTIAL, index=False)
                    print(f"  {len(results)} traites... (partiel sauve)", flush=True)
    except Exception as e:
        print(f"  ! {pp}: {e}", flush=True)
pd.DataFrame(results).to_csv(PARTIAL, index=False)
print(f"\n{len(results)} transcriptions | {len(errors)} erreurs", flush=True)

# --- nettoyage + validation format ---
df = pd.DataFrame(results)
df["transcription"] = df.apply(lambda r: clean_submission_text(r["transcription"], r["language"]), axis=1)
mask = df["transcription"].isna() | (df["transcription"].astype(str).str.strip() == "")
print(f"Lignes vides remplacees par 'a' : {int(mask.sum())}")
df.loc[mask, "transcription"] = "a"
assert list(df.columns) == ["id", "language", "transcription"], df.columns.tolist()
assert df["language"].isin(["kik","luo","kln","mas","som","swa"]).all(), "code ISO invalide"
assert (df["transcription"].astype(str).str.strip() != "").all(), "vide restant"

out = f"/scratch/submission_{REV.replace('/','_')}{_TAG}.csv"
df.to_csv(out, index=False)
print(f"\n=== CSV ECRIT : {out} ===")
print(df["language"].value_counts().to_string())
print(f"total lignes : {len(df):,}")
for lang in ["kik","luo","kln","mas","som","swa"]:
    s = df[df["language"] == lang]
    if len(s): print(f"  {lang} ({len(s):,}): {s.iloc[0]['transcription'][:70]}")
