# Published results on MGTAB

## Scope

- All results are for binary bot detection (bot vs. human) on MGTAB.
- RMNP and SAHG are excluded because their authors withdrew them.

## Conventions

Cell values:

- `TBD`: not yet checked.
- `not stated`: checked in the source; the paper does not report it.
- Text in quotation marks is quoted verbatim from the paper.
- `code: …`: what the authors' released code does, where the paper is silent or less specific.

Columns:

- **Venue, year**: checked against Crossref, including page or article numbers.
- **Accuracy, F1**: percentages, mean ± standard deviation, as printed in the paper.
- **F1 type**: `macro` or `binary`. None of the papers read so far defines it in the text.
- **Split**: train/validation/test protocol as described in the paper.
- **Runs**: number of runs (seeds) behind the mean ± standard deviation.
- **Relations**: graph relations the model uses. A note in parentheses gives what the paper's dataset description
  lists, which may differ from what the model uses.
- **Code**: the released code repository, if the paper gives one.
- **Source**: the table and section the numbers come from, and the version read (arXiv, proceedings or publisher PDF).
  For arXiv sources, the published version was not compared.
- **Access** (unread papers only): why the paper has not been read.

## Comparability

These scores are not directly comparable with ours, or with one another. Compare two scores only when both the split
and the F1 type match. None of the papers uses our split. See
[Why published scores cannot be ranked directly](#why-published-scores-cannot-be-ranked-directly).

## Papers read

| Paper (variant) | Venue, year | Accuracy | F1 | F1 type | Split | Runs | Relations | Code | Source |
|---|---|---|---|---|---|---|---|---|---|
| [MGTAB (RGT)](https://arxiv.org/abs/2301.01123) | Neurocomputing 647, 130490, 2025 | 92.1 ± 0.4 | 90.4 ± 0.5 | not stated; code: macro | random 7:2:1 | 5 seeds | follower, friend | [GraphDetec/MGTAB](https://github.com/GraphDetec/MGTAB) | Table 5, §5.1 (arXiv v2) |
| [BSG4Bot](https://arxiv.org/abs/2410.05356) | ICDE 2025, pp. 1236–1249 | 92.25 ± 0.7 | 88.92 ± 1.5 | not stated | "original" benchmark splits; ratio not stated | 5 | not stated (dataset table lists 7) | not stated | Table II, §IV-A (arXiv) |
| [BotVA](https://www.ijcai.org/proceedings/2026/358) | IJCAI 2026, pp. 3223–3231 | 91.74 ± 0.31 | 89.40 ± 0.39 | not stated | "fixed data splits"; ratio not stated | 5 | not stated | not stated | Table 1, §5.1 (proceedings) |
| [BotHP (RGT)](https://arxiv.org/abs/2506.00989) | KDD 2025, pp. 860–871 | 91.52 ± 0.16 | 83.74 ± 0.29 | not stated; code: binary | random 7:2:1 | 5 | follower, friend | [Peien429/BotHP](https://github.com/Peien429/BotHP) | Table 2, §4.1 (arXiv v1) |
| [BotHP (RGCN)](https://arxiv.org/abs/2506.00989) | KDD 2025, pp. 860–871 | 91.03 ± 0.48 | 82.49 ± 1.03 | not stated; code: binary | random 7:2:1 | 5 | follower, friend | [Peien429/BotHP](https://github.com/Peien429/BotHP) | Table 2, §4.1 (arXiv v1) |
| [RABot (RGCN)](https://arxiv.org/abs/2602.21749) | AAAI 2026, 40(2), pp. 1516–1524 | 91.16 ± 0.31 | 89.03 ± 0.28 | not stated | 70/20/10 | 5 | follower, friend | not stated | Table 1, §Experiments (arXiv v1) |
| [RABot (RGT)](https://arxiv.org/abs/2602.21749) | AAAI 2026, 40(2), pp. 1516–1524 | 90.74 ± 0.15 | 88.76 ± 0.16 | not stated | 70/20/10 | 5 | follower, friend | not stated | Table 1, §Experiments (arXiv v1) |
| [SeBot](https://arxiv.org/abs/2405.11225) | KDD 2024, pp. 3841–3852 | 90.46 ± 1.44 | 82.12 ± 2.42 | not stated; code: binary | same as the dataset papers; code: random 70/20/10 | not stated | not stated (dataset description lists 7) | [846468230/SEBot](https://github.com/846468230/SEBot) | Table 3, §5.1 (arXiv v1) |
| [MPS-Bot](https://doi.org/10.1145/3774904.3792485) | WWW 2026, pp. 4713–4721 | 91.22 ± 0.16 | 88.57 ± 0.17 | not stated; code: macro | same as earlier studies; code: random 7:2:1 | 5 | follower, friend | [AIandBD/MPS-Bot](https://github.com/AIandBD/MPS-Bot) | Table 2, §5.1 (publisher PDF) |
| [BotBR](https://doi.org/10.1145/3726302.3729908) | SIGIR 2025, pp. 392–402 | 92.57 ± 0.81 | 86.39 ± 1.19 | not stated | same as the dataset papers; ratio not stated | 5 | follower, following | not stated | Table 3, §5.3 (publisher PDF) |

## Papers still to read

| Paper | Venue, year | Accuracy | F1 | F1 type | Split | Runs | Relations | Code | Access |
|---|---|---|---|---|---|---|---|---|---|
| [BotMGTD](https://doi.org/10.1016/j.ipm.2026.104737) | IPM 63(6), 104737, 2026 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | closed; not accessed (library access expired) |
| [HEDGE](https://doi.org/10.1109/tifs.2026.3744622) | IEEE TIFS 2026, pp. 9170–9185 | TBD | TBD | TBD | TBD | TBD | TBD | TBD | closed; not accessed (library access expired) |

- Full title of HEDGE: "HEDGE: Hyperbolic-Enhanced and Dynamic Edge-Aware Graph Network for Social Bot Detection".
- BotMGTD: the DOI points to "Robust social bot detection via multi-relational and noise-aware representation
  modeling". Confirm in the PDF that this paper is the one that names BotMGTD.

## Why published scores cannot be ranked directly

The same baseline, RGT on MGTAB, gets different numbers in each paper:

| Reported by | RGT accuracy | RGT F1 |
|---|---|---|
| MGTAB paper (Table 5) | 92.1 ± 0.4 | 90.4 ± 0.5 |
| BotVA (Table 1) | 90.13 ± 0.74 | 86.65 ± 0.83 |
| BotHP (Table 2) | 89.84 ± 0.66 | 77.77 ± 1.93 |
| MPS-Bot (Table 2) | 89.53 ± 0.30 | 85.90 ± 0.65 |
| BotBR (Table 3) | 89.47 ± 0.60 | 79.97 ± 1.34 |
| BSG4Bot (Table II) | 89.76 ± 0.4 | 86.59 ± 0.8 |
| RABot (Table 1) | 89.58 ± 0.80 | 86.43 ± 1.12 |
| SeBot (Table 3) | 89.00 ± 1.35 | 79.26 ± 2.87 |

The papers also disagree about each other: BotVA reports 90.53 / 85.19 for BotHP and 90.86 / 85.48 for SeBot, while
their own papers report 91.52 / 83.74 and 90.46 / 82.12. It also reports 90.38 / 86.58 for BotBR, whose own paper reports
92.57 / 86.39.

**MPS-Bot's F1 gain over BotHP and SEBot may be a difference in F1 type.** Its Table 2 gives BotHP 91.10 / 82.97,
SEBot 90.40 / 82.06 and MPS-Bot 91.22 / 88.57: accuracy is close, F1 is about 6 points apart. The MPS-Bot code computes
macro-F1, while the BotHP and SEBot code computes binary F1, and the paper says it ran the baselines with their authors'
code. Our own BotHP run gives binary 82.9 and macro 88.4 from the same predictions (`results/bothp.csv`). This is our
inference; the paper does not say how the baseline F1 was computed.

## Points to fix elsewhere

- RGT's 90.4: the paper only says "F1-score". The official `RGT.py` computes macro-F1, which agrees with `TASKS.md`.
  Table 1 of `doc/new-proposal.pdf` calls it bot F1.
- BotHP: the paper says a random 7:2:1 split for training, validation and test. The released `process.py` evaluates on
  the 20% block (see `notebooks/bothp.ipynb`).
- BotBR: the paper does not define its F1. Its precision 84.18 and recall 88.82 fit its F1 and accuracy if both are for
  the bot class, which suggests binary F1. This is our inference, so the table says `not stated`.
