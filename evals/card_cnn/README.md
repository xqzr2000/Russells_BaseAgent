# Eval case 1: card CNN

After a Colab run, the chat's workspace has `outputs/baseagent-<id>/` with
`analysis.ipynb`, `card_cnn.pt` and `label_map.json`:

```bash
make eval-card                     # the newest run in workspace/
make eval-card NOTEBOOK=workspace/<chat id>/outputs/baseagent-<id>/analysis.ipynb
```

It prints PASS / FAIL / WARN for each check and exits with 1 if any fails:
the notebook ran; 125 jokers excluded; 260 test images; a 52-card label map with
consistent parts (also when the table sits one level down in the file); exact, rank and suit test accuracies with exact ≤ rank, suit;
no re-splitting; no credentials or shipped model files; both files saved; the wrong
test cards broken down into wrong rank and wrong suit, and a test accuracy with an interval
(what the `composite-labels` and `data-splitting` skills list under "Outputs"); and
`predict()` working in a fresh session from the saved files: the notebook's
functions, classes and constants, then the whole cell that defines `predict()`
(so a model loaded once at the top of that cell counts; its failing statements,
such as demo lines, are skipped and named). The image for `predict()` comes
from the dataset in the kagglehub cache (the data scientist downloads it), or
`--image`.

11 checks since round 3 (runs 1 and 2 were graded on the first 9).

Keep the result with the run: it is the baseline the next harness or skill
change is compared against.
