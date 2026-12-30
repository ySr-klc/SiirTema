# SiirTema — Theme Classification & Selective Abstention in Turkish Poetry

[![Open Live Demo In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ySr-klc/SiirTema/blob/main/siir_demo.ipynb)
[![Open Full Report In Colab](https://img.shields.io/badge/Colab-Full_Analysis_Notebook-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/ySr-klc/SiirTema/blob/main/Turkish_Poetry_Theme_Classification.ipynb)
[![Built with Bilge](https://img.shields.io/badge/Built_with-Bilge_9B-0F6E70)](https://bilge.gov.tr/license)
[![Code License: MIT](https://img.shields.io/badge/Code_License-MIT-blue.svg)](LICENSE)

> **Built with Bilge · Bilge ile geliştirilmiştir**  
> Fine-tuned from [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) and [`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) by the TÜBİTAK BİLGEM AI Institute under the **[TÜBİTAK Bilge Community License Agreement (`bilge-community-1.0`)](https://bilge.gov.tr/license)**.  
> *SiirTema is an independent open-source NLP engineering project and is not an official TÜBİTAK BİLGEM product.*

---

## Overview

Poetry resists forced single-label classification: when two independent human readers blindly annotated `102` Turkish poems in our study, they picked the exact same primary theme only **`53.9%`** of the time ($\kappa = 0.486$), jumping to **`71.6%`** (`80.2%` within the 9 themes) once secondary themes were counted.

**SiirTema** investigates three practical NLP engineering questions on **`15,381` poems across `439` poets** (9 themes, `12.7×` class imbalance) under **strict poet-disjoint evaluation** (zero poet overlap between train and test):

1. **Audited Multi-LLM Silver Supervision:** Can consensus silver labels (`Gemini Hydrogen` + verbatim quote verification + blind `Claude Opus 5.5` adjudication on `3,285` disagreements) train a reliable open-weight classifier?
2. **Three-Way Selective Abstention:** Instead of guessing blindly, can calibrated probability thresholds choose between **Single Theme**, **Two Blended Themes**, and **"I'm Not Sure" (Abstain)**?
3. **Domain Fine-Tuning vs. Base Scale & Tokenizer Specialization:** How does 4-bit QLoRA-tuned `Bilge 9B` compare against classical `TF-IDF`, `BERTurk` (`110M`), multilingual `Qwen3-8B`, `1B–1.7B` encoders/decoders, and `8` untrained `0-shot / 9-shot` setups?

---

## Key Measured Results

### 1. Poet-Disjoint 5-Fold Cross-Validation (`15,381` Poems, `439` Unseen Poets)

| Model | Params Trained | Exact Match | Strict Macro-F1 (95% Poet-Cluster CI) | 85%-Target Abstention Rate |
|---|---|---|---|---|
| `TF-IDF + Logistic Regression` | Linear | `62.4%` | `0.572 [0.552, 0.587]` | `35.5%` |
| `BERTurk (70/30 dual-theme loss)` | `110M (100%)` | `70.8%` | `0.687 [0.672, 0.700]` | `6.1%` |
| **`SiirTema-9B-QLoRA` (`Bilge 9B`)** | **`47.2M (0.56%)`** | **`77.5%`** | **`0.755 [0.740, 0.767]`** | **`2.6%`** |

* Wins **`5 / 5` folds** and **`9 / 9` themes** (`+0.068 [+0.058, +0.078]` Macro-F1 over `BERTurk`,measured against `Hydrogen` silver labels).
* **Selective prediction (`85%` target, out-of-fold thresholds):** Outputs **Single Theme** on `79.7%` of poems (`84.9%` hit), **Two Themes** on `17.7%` (`85.0%` hit), and **Abstains** on `2.6%` (where forced guesses would drop to **`32.5%`**).

### 2. Do Untrained 8B–9B Models Work Without Fine-Tuning? (`1,489` Test Poems, Identical Splits)

* Across `8` untrained configurations (`0-shot` & poet-disjoint `9-shot`, raw length-normalized log-likelihood & PMI prior calibration), **no untrained 8B–9B base model beat simple `TF-IDF` (`0.560`)**: `Bilge-9B-base` peaked at `0.380` and `Qwen3-8B-Base` at `0.481`.
* **4-bit QLoRA + 9-class linear head + `70/30` dual-theme soft loss** adds **`+0.341` Macro-F1** to `Bilge 9B` (`0.380 → 0.721` on single-split `v3`) with **`0%` formatting errors**.
* **Turkish Tokenizer Efficiency (Same NVIDIA A100-40GB):** `Bilge 9B` (`0.721`) and `Qwen3-8B` (`0.723`) tie on Macro-F1, while Bilge's Turkish-focused vocabulary encodes poems in **`33.7%` fewer tokens** (`143.6` vs. `216.5`), cutting training time by **`21%`** (`35.0` vs. `44.2` min) and peak VRAM by **`2.1 GB`**.

### 3. Blind Human Gold Check (`336` Poems by Reader A, `102` by Reader B — Poet & AI Hidden)

| Model | Reader A Strict Macro-F1 (`n=302`) | Reader B Strict Macro-F1 (`n=90`) | Top-1 Hits Reader's 1st or 2nd (A / B) | Reader's 1st in Model Top-2 (A / B) |
|---|---|---|---|---|
| `TF-IDF` | `0.471` | `0.397` | `56.6% / 54.4%` | `72.2% / 68.9%` |
| `BERTurk` | `0.566` | `0.457` | `65.2% / 62.2%` | `79.5% / 73.3%` |
| **`SiirTema-9B-QLoRA` (`Bilge 9B`)** | **`0.618`** | **`0.462`** | **`68.5% / 64.4%`** | **`82.5% / 72.2%`** |

* Clearly beats `TF-IDF` on Reader A (`+0.147 [+0.063, +0.233]`), sitting in the same moderate agreement band as LLM annotators (`Claude 0.599`, `Neon 0.612`, `Hydrogen 0.649`).
* Under strict **poet-cluster bootstrap**, the `+0.052 [-0.007, +0.109]` lead over `BERTurk` on Reader A crosses zero — we report both what is proven and where larger multi-annotator benchmarks are needed.

---

## Engineering Highlights & Bugs Caught

* **Corpus & Tokenizer Fairness:** Repaired missing stanza line breaks in `11,308` (`60.6%`) web-scraped poems (`kod/01_veri_onar.py`) and replaced an unfair `384`-token cutoff (`22.5%` Qwen truncation vs. `12.2%` BERTurk) with a `100–1,200` character scope (**`0` truncated val/test poems** across all models).
* **Forensic Label Audit:** Detected and permanently rejected an earlier bulk-edited CSV after proving `98%` of its `752` altered labels matched a shallow `TF-IDF` shortcut.
* **Library Bug Caught (`SiraliTrainer`):** Identified that `transformers` `group_by_length` scrambled evaluation row order (`0.67 → 0.11` F1 drop), mathematically verified exact permutation recovery (`0.111 → 0.673`), and enforced sequential evaluation with ID assertions.

---

## Repository Structure

| Path | Description |
|---|---|
| [`Turkish_Poetry_Theme_Classification.ipynb`](Turkish_Poetry_Theme_Classification.ipynb) | **Start here:** Full English report, code, statistical tests & embedded figures (readable on GitHub without running) |
| [`siir_demo.ipynb`](siir_demo.ipynb) | **Interactive Colab GPU Demo:** Paste any Turkish poem; displays 9-theme probabilities & 3-way abstention decision |
| [`Presentation_Turkish_Poetry_Themes.pptx`](Presentation_Turkish_Poetry_Themes.pptx) | 17-slide visual summary deck with speaker notes |
| [`kod/`](kod/) | Data repair (`01`), prompt packet generation, consensus voting (`11`), 5-fold splitting (`12`), and evaluation scripts (`16`, `17`) |
| [`egitim/`](egitim/) | Executed Colab GPU training notebooks (`siir_5kat.ipynb`, `siir_deneyleri_v3_asama1..4.ipynb`, `siir_egitilmemis_kiyas_tam.ipynb`) |
| [`veri/`](veri/) | **Copyright-sanitized metadata only** (anonymous `siir_id`, structural stats, poet folds & human/LLM theme labels — **zero poem texts**) |
| [`sonuclar_5kat/`](sonuclar_5kat/) & [`sonuclar_v3/`](sonuclar_v3/) | Out-of-fold & single-split `olasilik.npz` probability matrices, timing logs, and summary CSVs |
| [`NOTICE`](NOTICE) & [`LICENSE`](LICENSE) | `Built with Bilge` (`bilge-community-1.0`) notice and MIT code license |

---

## Reproducing the Analysis & Running the Live Demo

### 1. Reproduce Every Table & Figure on CPU (~5 seconds, no GPU needed)
```bash
pip install -r requirements.txt
jupyter execute Turkish_Poetry_Theme_Classification.ipynb
```

### 2. Run the Interactive Poem Demo on Google Colab (`T4` / `L4` / `A100`)
1. Click **[Open Live Demo In Colab](https://colab.research.google.com/github/ySr-klc/SiirTema/blob/main/siir_demo.ipynb)** (opens [`siir_demo.ipynb`](siir_demo.ipynb)).
2. Accept the upstream model license once at [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) and add your Hugging Face Read token to **Colab Secrets** as `HF_TOKEN`.
3. Select a GPU runtime (`T4`, `L4`, or `A100`) and click **Runtime → Run all** — the notebook automatically downloads the `SiirTema-9B-QLoRA` adapter from [GitHub Releases (`v1.0.0`)](https://github.com/ySr-klc/SiirTema/releases/tag/v1.0.0) and launches the interactive classifier.

---

## Copyright & Licensing Notice

* **Poem Copyright (Turkish Law No. 5846 / FSEK):** Raw poem texts, titles, and quoted verses are **not** included in this repository.
* **Model Attribution:** **Built with Bilge** (*Bilge ile geliştirilmiştir*). Upstream foundation models [`BILGEM-AI/Bilge-9B-base`](https://huggingface.co/BILGEM-AI/Bilge-9B-base) and [`BILGEM-AI/Bilge-embedding-1B`](https://huggingface.co/BILGEM-AI/Bilge-embedding-1B) are licensed under the **[TÜBİTAK Bilge Community License Agreement](https://bilge.gov.tr/license)**. Code and scripts are licensed under the [MIT License](LICENSE).
