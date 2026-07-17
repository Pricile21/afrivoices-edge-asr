# Data Card — AfriVoices-KE (African Next Voices)

> This is the **organisers' official dataset card**, reproduced here to accompany the submission
> as required by the competition rules ("*Any data or model cards provided by organizers must
> accompany the final submission*"). Source: the **African Next Voices** organisation on Hugging
> Face (https://huggingface.co/African-Next-Voices) and the Kaggle competition
> [AfriVoices East Africa: ASR Hackathon](https://www.kaggle.com/competitions/afri-voices-east-africa-asr-hackathon).
> All rights and licensing remain with the organisers.

## Overview

**African Next Voices: Pilot Data Collection in Kenya** is part of a larger initiative to support
African-language speech technology. The project is **funded by the Gates Foundation** and led by the
**KenCorpus Consortium**, a coalition of Kenyan universities and research centres. It includes
**scripted and unscripted** speech across multiple domains and five languages (plus Swahili),
collected through **ethical, community-led** processes.

## Contributors

| Institution | Language(s) |
|---|---|
| Maseno University | Dholuo & Somali |
| USIU-Africa | Maasai |
| Kabarak University | Kalenjin |
| DeKUT & LDRI | Kikuyu |

Host / organiser of the Kaggle competition: **Digital Umuganda**.

## Languages

| Language | Dialects | ISO | Scripted (h) | Unscripted (h) | Total (h) |
|---|---|---|---|---|---|
| Swahili | Nairobi/Kisii/Wajir/Mombasa/Nakuru, Tanzania (Dar-es-Salaam) | swa | 0 | 2 979 | 2 979 |
| Kikuyu | Gĩ-Kabete, Ki-Mathira, Ki-Muranga, Ki-Ndia & Gĩ-Gichugu | kik | 183 | 571 | 754 |
| Dholuo | Nyandwat, Milambo | luo | 195 | 528 | 723 |
| Somali | Maxatire (Kenya), Mogadishu | som | 118 | 884 | 1 002 |
| Kalenjin | Nandi & Kipsigis | kln | 122 | 399 | 521 |
| Maasai | Kimasaai & Kisamburu | mas | 51 | 454 | 505 |

## Domains

Agriculture & Food · Everyday Scenarios · Financial Transactions · Digital Government Services ·
Named Entity Recognition · Role Play · Extempore Stories · Healthcare · News & Media ·
Education & Technology · Customer Care Scenarios.

## Splits

`train` (85 %) · `dev` (5 %) · `dev_test` (5 %) · `test` (5 %, held out for public leaderboards).
**All subsets are speaker-disjoint** to support fair benchmarking and minimise data leakage.

## Columns

| Column | Description |
|---|---|
| `mediaPathId` | Unique identifier for the audio file path |
| `recorder_uuid` | Unique ID assigned to the speaker/contributor |
| `domain` | Content domain (e.g. Healthcare, Agriculture) |
| `translatedText` (scripted) | English translation of the spoken content |
| `actualSentence` (scripted) | Original utterance in the native language |
| `duration` | Length of the audio in seconds |
| `sentenceSource` | Origin of the sentence |
| `language` | Language of the utterance |
| `sentenceDialect` | Dialect variation used |
| `type` | Whether the utterance is scripted or unscripted |
| `transcript` (unscripted) | Transcript of spontaneous speech |
| `prompt type` (unscripted) | Prompt used to elicit spontaneous speech |

## Data repositories

- **Training:** [`Anv-ke`](https://huggingface.co/Anv-ke) (Kikuyu, Dholuo, Kalenjin, Maasai, Somali·Maxatire) ·
  [`DigitalUmuganda/Afrivoice_Swahili`](https://huggingface.co/datasets/DigitalUmuganda/Afrivoice_Swahili) ·
  `DigitalUmuganda/Afrivoice` (Somali·Mogadishu, under the `Somali/*` path)
- **Test:** `digitalumuganda/anv-test-data-nt` (Kaggle)

## Disclaimer (organisers')

> This dataset is provided for research and development of ASR and related technologies. Any use
> that facilitates surveillance, discrimination, exploitation or unethical profiling is strictly
> prohibited. The creators disclaim liability for misuse that violates ethical guidelines, privacy
> rights or community consent.

## License

**Creative Commons Attribution 4.0 International (CC BY 4.0).**

## Citation

```bibtex
@misc{wanzare2026afrivoiceske,
  title         = {AfriVoices-KE: A Multilingual Speech Dataset for Kenyan Languages},
  author        = {Lilian Wanzare and Cynthia Amol and Ezekiel Maina and Nelson Odhiambo and
                   Hope Kerubo and Leila Misula and Vivian Oloo and Rennish Mboya and
                   Edwin Onkoba and Edward Ombui and Joseph Muguro and Ciira wa Maina and
                   Andrew Kipkebut and Alfred Omondi Otom and Ian Ndung'u Kang'ethe and
                   Angela Wambui Kanyi and Brian Gichana Omwenga},
  year          = {2026},
  eprint        = {2604.08448},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2604.08448}
}
```
Accepted at the **LREC SIGUL 2026** Joint Workshop. Principal Investigator: **Dr. Lilian Wanzare**.
