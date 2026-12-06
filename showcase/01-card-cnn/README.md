# Task 01: card classifier

**Closed 2026-12-05 after 8 runs.**

Jack got one message in the chat room: train a small CNN on a Kaggle playing-card dataset
on a Colab T4 within 15 minutes, and return the notebook, the weights and a label map. He
delegated it to the data scientist, which inspected the data, wrote the notebook cell by
cell, smoke-tested it on the Codespace CPU, then ran it on Colab. The task was the first
real test of the data scientist's harness.

## The final run (run 8)

[![Jack's reply at the end of run 8, with the three downloads](deliverables/jack-reply-run-8.jpg)](deliverables/Kaggle_Card_CNN_20261205.mp4)

[Screen recording](deliverables/Kaggle_Card_CNN_20261205.mp4) (36 s, cut down from the
11-minute run): the chat's settings (GPT-6 Luna, Colab T4), the prompt, the data scientist's
progress through the smoke run and the Colab run, and Jack's reply with the downloads.

| Test set (260 cards) | Run 8 |
| --- | --- |
| Exact card | 88.8% (95% interval 85.0–92.7%) |
| Rank / suit | 90.0% / 98.1% |
| Grader | 11/11 ([`evals/card_cnn/`](../../evals/card_cnn/)) |
| Time | 681 s in total: 2 smoke runs, 1 Colab run, 350 s of training |

## What Jack delivered

These are the files Jack returned in run 8, unchanged.

| File | What it is |
| --- | --- |
| [`analysis.ipynb`](deliverables/analysis.ipynb) | The executed notebook from the Colab T4, with every output: the data audit (jokers and a broken CSV row excluded, a check for duplicate images across splits), the training log, the test results with the interval and a mistake breakdown, image grids of right and wrong predictions, and a `predict()` demo. [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/xqzr2000/Russells_BaseAgent/blob/main/showcase/01-card-cnn/deliverables/analysis.ipynb) |
| [`card_cnn.pt`](deliverables/card_cnn.pt) | The trained weights (764 KB): a PyTorch state dict for the notebook's `SmallCardCNN` (four conv blocks, 52 outputs), the checkpoint with the best validation accuracy |
| [`label_map.json`](deliverables/label_map.json) | Class index → card name, rank and suit, for the 52 standard cards |
| [`Kaggle_Card_CNN_20261205.mp4`](deliverables/Kaggle_Card_CNN_20261205.mp4) | The screen recording above |
| [`jack-reply-run-8.jpg`](deliverables/jack-reply-run-8.jpg) | Jack's final reply, from the recording |

To run the notebook again, open it in Colab with a T4 runtime and run all cells. It
downloads the dataset itself with KaggleHub; nothing needs uploading.

To use the model on your own card photo: put `card_cnn.pt` and `label_map.json` in the
notebook's `OUTPUT_DIR`, run the cells that define `letterbox_image`, `SmallCardCNN` and
`predict`, then call `predict("my_card.jpg")`. The weights hold tensors only, so they load
with `torch.load(..., weights_only=True)`.

## More on this task

| File | What's in it |
| --- | --- |
| [`TASK.md`](TASK.md) | The task, why it was chosen, and the exact prompt used |
| [`HARNESS.md`](HARNESS.md) | What we built so the agent could do it, each change with the failure it answered and its PR |
| [`RESULTS.md`](RESULTS.md) | All eight runs, what went wrong in each and what changed, and what I learned |
