# Evals

Graders for real agent runs, run by hand (they are not part of `make test`). Each
eval case is a task given to Jack in the chat room; its grader checks what came back.
One folder per case: the grader and a README with how to run it and what it checks.

| Case | Task | Folder |
| --- | --- | --- |
| 1 | Card CNN: rank and suit from full-card images (Kaggle `gpiosenka/cards-image-datasetclassification`, Colab T4) | [`card_cnn/`](card_cnn/) |
| 2 | DABStep: multi-step data analysis over a payments business's tables and documents; dev scoring, submission checks, our leaderboard results | [`dabstep/`](dabstep/) |
| 3 | Spider 2.0-Lite, SQLite part: text-to-SQL over 30 databases, 45 dev / 90 held-out questions split by database ([results](../showcase/03-spider/)) | [`spider/`](spider/) |

`manifest.py` is shared by the batch runners: what a run ran on (code, skills, data, the agent's
prompt, tools and settings), checked before a stopped run is continued.
