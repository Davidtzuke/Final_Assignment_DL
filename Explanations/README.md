# Explanations — Fish Counting Final Assignment

This folder is **not part of the submission**. It is a study guide that walks
through every section of `Assignment.ipynb` and explains *why* the code looks
the way it does. Read it alongside the notebook.

## How to use

Open these files in order — each one corresponds to one section of the notebook:

| # | File | What it covers |
|---|------|----------------|
| 0 | [`00_running_on_colab.md`](00_running_on_colab.md) | Step-by-step: uploading to Drive, connecting to a T4 GPU, mounting Drive, running the notebook |
| 1 | [`01_dataset_class.md`](01_dataset_class.md) | The `FishDataset` class — how it reads images and parses annotations |
| 2 | [`02_augmentations_and_split.md`](02_augmentations_and_split.md) | The two transform pipelines, the train/val split trick, the data loaders |
| 3 | [`03_model.md`](03_model.md) | The ResNet18-based regression model, transfer learning, in-model normalization |
| 4 | [`04_optimizer_loss_scheduler.md`](04_optimizer_loss_scheduler.md) | AdamW, Cosine schedule, Smooth-L1 loss, hyperparameter choices |
| 5 | [`05_training_loop.md`](05_training_loop.md) | The training procedure, best-checkpoint saving |
| 6 | [`06_evaluation_and_nrmse.md`](06_evaluation_and_nrmse.md) | The evaluation loop, NRMSE explained from scratch |
| 7 | [`07_what_to_fill_in_before_submitting.md`](07_what_to_fill_in_before_submitting.md) | The team-info cell, motivation cells, and final checks |

## Rubric ↔ file mapping

If you want to check that we've covered each grading criterion:

* **Rubric 1.1 Dataset class (3.0 pt)** → `01_dataset_class.md`
* **Rubric 1.2 Augmentations (0.5 pt)** → `02_augmentations_and_split.md`
* **Rubric 1.3 Data splitting (0.5 pt)** → `02_augmentations_and_split.md`
* **Rubric 2 Model (2.0 pt)** → `03_model.md`
* **Rubric 3.1 Optimization choices (0.5 pt)** → `04_optimizer_loss_scheduler.md`
* **Rubric 3.2 Training loop (1.0 pt)** → `05_training_loop.md`
* **Rubric 3.3 Evaluation loop (1.0 pt)** → `06_evaluation_and_nrmse.md`
* **Rubric 3.4 Training procedure (0.5 pt)** → `05_training_loop.md`
* **Rubric 4 Test performance (1.0 pt)** → `06_evaluation_and_nrmse.md`
