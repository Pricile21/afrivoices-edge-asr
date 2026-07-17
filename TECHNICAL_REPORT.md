# Technical Report — Unified Edge ASR for Six East African Languages

**Competition:** AfriVoices East Africa ASR Hackathon
**Author:** Pricile GANGBE
**Model:** `Pricile/afrivoices-edge-asr` (checkpoint `wbertcur-step-16500`)
**License:** MIT

---

## 1. Problem statement

Build a **single unified** speech-to-text model covering six East African languages —
Swahili (`swa`), Kikuyu (`kik`), Dholuo (`luo`), Kalenjin (`kln`), Maasai (`mas`) and
Somali (`som`) — that is **deployable on the edge**:

| Constraint | Limit |
|---|---|
| Parameters | ≤ 1 B |
| Peak RAM | ≤ 8 GB |
| Compute | CPU only |
| Latency | ≤ 2× real time (RTF ≤ 2.0) |
| License | Permissive (Apache / MIT / BSD / MPL) |

The competition metric is the **unweighted mean of the per-language Word Error Rate**
(macro-WER) — every language counts equally, so the low-resource languages
(`kln`, `mas`, `som`) dominate the score and are the primary optimisation target.

---

## 2. Model

### 2.1 Backbone

We fine-tune **`facebook/w2v-bert-2.0`** — a 580 M-parameter Conformer speech encoder
released under the **MIT** license. It was chosen because:

* it is **MIT-licensed and ≤ 1 B parameters**, so it is edge-legal by construction;
* its input is an **80-channel mel-spectrogram** (via the SeamlessM4T feature extractor,
  160-dim after stacking) rather than a raw-waveform CNN front-end, which makes it robust
  and cheap to run on CPU;
* the same backbone won the analogous Kinyarwanda ASR task, giving a strong prior for
  Bantu / East-African phonotactics.

A fresh **character-level CTC head** is trained on top of the encoder. The vocabulary is
the union of the per-language allowed character sets (Latin a–z, the Kikuyu vowels `ĩ`/`ũ`,
and the apostrophe used in Dholuo/Kalenjin), plus a word-delimiter `|`, `[UNK]` and `[PAD]`.

### 2.2 Text normalisation

A single canonical `normalize()` function is applied **identically at training, language-model
construction and inference**. It lower-cases, applies NFC Unicode normalisation, repairs a
recurrent **mojibake** artefact (UTF-8 mis-decoded as Windows-1252 — the typographic
apostrophe `’` → `â€™`, affecting ~9 % of Dholuo lines and some Kalenjin/Somali), maps the
typographic apostrophe to ASCII `'`, and restricts characters to the per-language set.
Consistency of this function across the pipeline is critical: an apostrophe dropped at
training time but kept in the reference would inflate WER on Dholuo, where `ng'` is a
distinct phoneme.

---

## 3. Training

### 3.1 Length curriculum

Training an ASR CTC model directly on long, variable-length utterances diverges (a control
run on 60 s audio from scratch collapsed toward the blank token). We therefore adopt a
**length curriculum**: the maximum audio duration admitted into a batch increases in steps as
training progresses:

```
15 s  →  30 s  →  45 s  →  60 s
```

Each step unlocks longer utterances only once the model is stable on shorter ones. This
curriculum both stabilises optimisation and progressively unblocks the hardest language
(`mas`), whose greedy WER fell from 0.875 to 0.585 across the schedule.

### 3.2 Language re-weighting

Because the metric is macro-averaged and `kln`/`mas`/`som` are both harder and lower-resource,
the round-robin data interleaver **over-samples** them:

```
kln × 4     mas × 4     som × 2     (kik, luo, swa × 1)
```

### 3.3 Hyper-parameters

| | |
|---|---|
| Optimiser | AdamW, cosine schedule |
| Learning rate | 5e-5, warmup 1000 steps |
| Effective batch | 32 (batch 2 × grad-accum 16) |
| Precision | bf16 + gradient checkpointing |
| Max-grad-norm | 0.5 |
| Weight averaging | EMA (decay 0.9999) — pushed checkpoints hold EMA weights |
| Seed | 42 |
| Schedule | up to 20 000 steps; **best checkpoint = step 16 500** |

Evaluation is a **per-language macro-WER on a held-out dev set** (2 000 clips/language),
computed exactly like the Kaggle metric so the offline signal tracks the leaderboard.

### 3.4 Convergence

The curriculum plateaus at **step 16 500** (greedy dev macro-WER 0.3547). Beyond that point
the validation loss keeps falling while WER rises — i.e. the model memorises. This floor was
confirmed by multiple continuation experiments (Section 6).

---

## 4. Decoding — CTC + n-gram language model

Greedy CTC decoding leaves a large amount of performance on the table. We add a **word-level
KenLM shallow fusion** via `pyctcdecode`:

* a **4-gram** KenLM per language, built from the training transcripts, **augmented with web
  text** for the two languages where it helps most (Somali — CC-100; Kalenjin — a Zenodo
  corpus). The 4-gram order transfers well to the test distribution;
* **beam width 100**;
* **per-language `(alpha, beta)`** fusion weights, tuned on dev;
* a **60 s sliding window with 1 s overlap** for long utterances, with sub-0.5 s residual
  segments discarded to avoid degenerate CTC repetitions.

The language model is decisive: it lowers the dev macro-WER from **0.3547 (greedy)** to
**0.2866**, i.e. a **−0.068** absolute improvement — the single largest lever in the pipeline
after the acoustic model itself.

---

## 5. Results

| Configuration | Dev macro-WER | Kaggle (public) |
|---|---|---|
| Greedy (no LM) | 0.3547 | — |
| + KenLM 4-gram (web) + per-language α/β | **0.2866** | **0.37236** |

`wbertcur-step-16500` with web-augmented 4-gram KenLM and per-language fusion weights is our
**edge-legal submission** (see the Hardware Validation Report). The offline→online gap is
stable (~+0.095), so the dev macro-WER is a reliable proxy for the leaderboard.

---

## 6. Ablations & negative results

A substantial part of the effort went into establishing what does **not** help, which is
itself a useful result for reproducibility.

| Experiment | Outcome |
|---|---|
| From-scratch on 60 s audio (no curriculum) | Diverges (collapse to blank) |
| Warm-restart of the converged model + language re-weighting + extra dialect data | Best dev score but **generalises badly** on the test set — a classic over-fit trap |
| Checkpoint averaging ("model soup") of late checkpoints | No improvement |
| Language-model corpus cleaning | No effect (single-character words are legitimate in several of these languages) |
| Test-time augmentation (noise / pitch / band-stop, logit averaging) | **Hurts** — pitch-shift misaligns the CTC time axis |
| Generative Error Correction (ByT5-small, hyp→ref, 9 000 pairs) | Learns the **identity function** (copies its input); no gain |
| Regularised continuation (SpecAugment + higher dropout) at LR 2e-5 and 5e-6 | Plateaus **above** the step-16 500 floor — confirms convergence |

**Conclusion.** The step-16 500 checkpoint sits at the acoustic model's generalisation floor
for this data budget; further gains require either more/cleaner data or a stronger language
model, not more optimisation of the existing checkpoint.

---

## 7. Data

| Language | Source |
|---|---|
| `kik` | `Anv-ke/kikuyu` |
| `luo` | `Anv-ke/Dholuo` |
| `kln` | `Anv-ke/Kalenjin` |
| `mas` | `Anv-ke/Maasai` |
| `som` | `Anv-ke/Somali` |
| `swa` | `DigitalUmuganda/Afrivoice_Swahili` |

Language-model text augmentation: Somali — CC-100; Kalenjin — Zenodo corpus.

A data-integrity issue was found and fixed: one Kikuyu sub-collection had corrupted `ĩ`/`ũ`
encodings that fragmented words into single-character noise; it was detected with a
`(?:\b[a-z] ){3,}` heuristic and purged before training.

---

## 8. Reproducibility

All training, decoding, submission and edge-validation scripts are released (see `README.md`).
The model is public at `Pricile/afrivoices-edge-asr` (checkpoint `wbertcur-step-16500`, weights and
per-language KenLM binaries included) under the MIT license. The pipeline is deterministic (seed 42) and each script is parameterised by
environment variables documented in the README.
