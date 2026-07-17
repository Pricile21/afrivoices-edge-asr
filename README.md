# AfriVoices Edge ASR — Unified Speech-to-Text for Six East African Languages

Training, decoding, submission and edge-validation code for the
**AfriVoices East Africa ASR Hackathon** (Digital Umuganda / KenCorpus).

A **single, edge-deployable** ASR model covering **Swahili (`swa`), Kikuyu (`kik`),
Dholuo (`luo`), Kalenjin (`kln`), Maasai (`mas`) and Somali (`som`)**.

- 🤗 **Model weights + KenLM + full cards:** https://huggingface.co/Pricile/afrivoices-edge-asr
- 📄 **Technical report:** [`TECHNICAL_REPORT.md`](TECHNICAL_REPORT.md) · [`TECHNICAL_REPORT.pdf`](TECHNICAL_REPORT.pdf)
- 🔧 **Hardware validation:** [`HARDWARE_VALIDATION_REPORT.md`](HARDWARE_VALIDATION_REPORT.md)
- 🗂️ **Data card:** [`DATA_CARD.md`](DATA_CARD.md) · **Model card:** [`MODEL_CARD.md`](MODEL_CARD.md)

## Model

| | |
|---|---|
| **Backbone** | [`facebook/w2v-bert-2.0`](https://huggingface.co/facebook/w2v-bert-2.0) (Conformer, 580 M, MIT) |
| **Head** | character-level CTC |
| **Decoder** | per-language 4-gram KenLM (shallow fusion, `pyctcdecode`) + per-language α/β |
| **Checkpoint** | `wbertcur-step-16500` |
| **License** | MIT |

## Edge compliance (validated — see hardware report)

| Requirement | Limit | Measured |
|---|---|---|
| Parameters | < 1 B | **0.58 B** |
| Peak RAM | ≤ 8 GB | **5.53 GB** (single language, int8) |
| Compute | CPU only | CPU only |
| Latency (RTF) | ≤ 2.0 | **0.156** (4 cores, Raspberry-Pi-class) |

## Results

| Configuration | Dev macro-WER | Kaggle (public) |
|---|---|---|
| Greedy (no LM) | 0.3547 | — |
| + web-augmented 4-gram KenLM + per-language α/β | **0.2866** | **0.37236** |

Metric = unweighted mean of per-language WER (macro).

## Approach (summary)

- **Length curriculum** — max audio 15 s → 30 s → 45 s → 60 s (training on long clips from scratch collapses to blank).
- **Language re-weighting** — `kln`×4, `mas`×4, `som`×2 (the macro metric is dominated by the low-resource languages).
- **Canonical `normalize()`** applied identically at train / LM-build / inference, incl. a mojibake repair for the Dholuo `ng'` apostrophe.
- **Shallow-fusion KenLM** per language (4-gram, web-augmented for `som`/`kln`), beam 100, per-language `(α, β)` tuned on dev.
- **60 s sliding window** (1 s overlap) for long-form decoding.

Full methodology, ablations and **negative results** (GER, TTA, model soup, augmentation, unigram/decoding sweeps — all confirmed not to help beyond the acoustic floor) are in the [technical report](TECHNICAL_REPORT.md).

## Repository layout

```
code/
  train_phase1.py … train_phase4.py   # length-curriculum training (15→30→45→60 s)
  wbert_a4.py                          # per-language α/β fusion-weight tuning (A4)
  web_lm_build.py                      # build per-language web-augmented 4-gram KenLM
  compass_wbertcur.py / compass_greedy.py   # dev macro-WER evaluation (= Kaggle metric)
  submit_wbertcur.py / submit_greedy.py     # test-set inference → submission CSV
  beam_sweep.py                        # decoding beam / α-β sweep
  wbertcur_latency.py / latency_fulltest.py # CPU int8 edge-latency measurement
  ab.json                              # per-language α/β weights
```

## Reproduce

The pipeline is deterministic (seed 42). Each script is parameterised by environment
variables (documented in the technical report). Model weights and per-language KenLM
binaries are published at
[`Pricile/afrivoices-edge-asr`](https://huggingface.co/Pricile/afrivoices-edge-asr).

## Dataset & citation

Trained on **AfriVoices-KE** (*African Next Voices — Pilot Data Collection in Kenya*),
released by the KenCorpus Consortium and Digital Umuganda under **CC BY 4.0**.
See [`DATA_CARD.md`](DATA_CARD.md). Please cite Wanzare et al., 2026
(*AfriVoices-KE: A Multilingual Speech Dataset for Kenyan Languages*, arXiv:2604.08448).

## License

MIT — see [`LICENSE`](LICENSE). Backbone `w2v-bert-2.0` is likewise MIT.
