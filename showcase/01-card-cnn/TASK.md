# Task 01: card classifier

## The task

Given in the chat room, with **Settings → Notebook compute → Colab T4**:

- **Data:** the public Kaggle dataset
  [`gpiosenka/cards-image-datasetclassification`](https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification),
  photos of single playing cards with shipped train, validation and test splits and a CSV
  that lists every image.
- **Goal:** train a small CNN from scratch that reads the card from the image, and report
  the exact card, the rank and the suit accuracy on the test set.
- **Deliver:** the executed notebook, the model weights (`card_cnn.pt`), the label map
  (`label_map.json`), and a `predict()` that works from those saved files in a fresh
  session. The final run's files are in [`deliverables/`](deliverables/).
- **Constraints:** a fixed training-time budget on one Colab T4; the shipped splits are
  used as they are; jokers are not a rank-and-suit card, so they are excluded and counted.

## Why this task

It was never about the accuracy. A small image task touches every part of a real run: a
dataset the agent has never seen, a GPU it can't reach from the Codespace, files that
must come back, and a result someone has to check. It was the workout for the data
scientist's harness before any competition work.

The label is also a small trap: a card is a rank *and* a suit. Whether the model has one
52-way head or two heads, and how rank and suit are read back, is a real design choice.
It became the `composite-labels` skill.

## Who ran it

- **Agent:** the data scientist, delegated by Jack: gpt-5-mini for runs 1–6, GPT-6 Luna from
  run 7.
- **Compute:** drafts and smoke runs on the Codespace CPU; the real run on a Colab T4
  through the Colab CLI.
- **Russell:** gave the task, watched the runs, and decided each round of changes.
- **Claude:** reviewed each run and drafted the harness changes and skills for Russell's
  review.
- **Grading:** [`evals/card_cnn/`](../../evals/card_cnn/) (`make eval-card`).

## The prompt used

```text
Jack, delegate this to the data science agent and pass the task below word for word.

Create and run a Colab notebook that trains a small CNN to recognize playing cards from full-card images.

Dataset: https://www.kaggle.com/datasets/gpiosenka/cards-image-datasetclassification/data
Download it in the notebook with KaggleHub. No inputs need uploading.

Labels: predict both rank and suit, such as "queen of hearts." For this baseline, use the 52 standard cards and report how many Joker images were excluded from each split.

Preprocessing: preserve the entire image. Resize with padding (letterbox) to 128 px if needed, never crop. To save time, decode every image once into in-memory tensors, then train from those tensors.

Splits and evaluation: use the dataset's train, valid and test splits. Choose the best checkpoint by validation accuracy. Report exact-card accuracy, rank accuracy and suit accuracy on the held-out test set. Show a few correct predictions and a few mistakes as image grids with true and predicted labels.

Time budget: the whole Colab run, including the download, must finish within BaseAgent's 15-minute limit. Keep training to about 6 minutes, and stop by elapsed time if needed. Print the time taken by each stage.

Outputs: save these to OUTPUT_DIR and declare them as the notebook's outputs:
- card_cnn.pt (best checkpoint weights)
- label_map.json (class index → card name, rank and suit)

Inference: the last cell defines predict(path) and accepts one full-card image. It applies the same padding and resizing, then prints the predicted rank and suit with confidence. Demo it on one test image; don't ask for an upload, because the notebook runs unattended.

Return the executed .ipynb with its outputs, card_cnn.pt and label_map.json.
```
