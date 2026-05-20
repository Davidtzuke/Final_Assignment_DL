# 02 — Augmentations and the train / val / test split

> Covers Rubric 1.2 (Augmentations) and Rubric 1.3 (Data splitting).

## Why we need data augmentation

We have ~700 training images after the 85 / 15 split. Deep CNNs have millions
of parameters, so they will happily *memorize* a few hundred images and then
fail on anything new. Data augmentation cheaply creates new "views" of each
training image during training so the model sees more variety than what's
literally on disk.

## What augmentations are safe for *counting*?

The ground truth is the *number of fish in the image*. So any augmentation we
apply must **preserve the count**. That rules out a few things people normally
use:

| Augmentation                  | Used? | Why / why not                                          |
|-------------------------------|:-----:|--------------------------------------------------------|
| `RandomHorizontalFlip`        | ✅    | A mirrored scene still contains the same fish.         |
| `RandomVerticalFlip`          | ✅    | Same argument. The camera angle is roughly horizontal but the *count* is unchanged. |
| `ColorJitter`                 | ✅    | Underwater lighting / turbidity already varies; this teaches the model robustness to it. |
| `GaussianBlur` (low prob.)    | ✅    | Simulates focus variation. Still preserves count.      |
| `RandomCrop` / `RandomResizedCrop` | ❌ | Could chop fish out of the frame → label is wrong.   |
| `RandomErasing` / Cutout      | ❌    | Could blot out a fish → label is wrong.                |
| `RandomRotation` (large angle)| ❌    | Introduces black borders the network would learn to read as a feature; the rotation itself is fine count-wise but borders are not. We could rotate then center-crop, but that brings the cropping problem back. |

## The two pipelines

```python
train_transforms = transforms.Compose([
    transforms.ToTensor(),                                            # (1)
    transforms.RandomHorizontalFlip(p=0.5),                           # (2)
    transforms.RandomVerticalFlip(p=0.5),                             # (2)
    transforms.ColorJitter(brightness=0.2, contrast=0.2,              # (3)
                           saturation=0.2, hue=0.05),
    transforms.RandomApply(                                           # (4)
        [transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))],
        p=0.3,
    ),
])

eval_transforms = transforms.Compose([
    transforms.ToTensor(),                                            # only (1)
])
```

What each step does:

1. **`ToTensor()`** — converts `np.uint8 HWC` ∈ [0, 255] to
   `torch.float32 CHW` ∈ [0, 1]. The model later normalizes ImageNet-style
   *inside* its `forward()`, so we keep things in [0, 1] here.
2. **`RandomHorizontalFlip` / `RandomVerticalFlip`** — each flip happens
   independently with 50 % probability, giving 4 possible orientations.
3. **`ColorJitter`** — randomly perturbs brightness/contrast/saturation by
   ±20 % and hue by ±0.05. Hue jitter is kept small because the *teal*
   underwater colour is part of the scene; large hue shifts would be unphysical.
4. **`RandomApply([GaussianBlur(...)], p=0.3)`** — 30 % of the time, apply a
   slight blur. The blur radius is randomly chosen from σ ∈ [0.1, 1.5].

`eval_transforms` deliberately has **only** `ToTensor()`. The validation and
test metrics must measure the model's performance on real, unaugmented images;
otherwise the numbers we report would be optimistic for some augmentations and
pessimistic for others, and you couldn't compare runs.

## The train / val split — and how we handle "same indices, different transforms"

The dataset only ships `trainval` and `test`. We need to carve a validation set
out of `trainval` ourselves, **and** the validation samples must go through the
*clean* transform pipeline while the training samples go through the
*augmented* one. That requires a small trick:

```python
trainval_augmented = FishDataset(transforms=train_transforms, set_type="trainval")
trainval_clean     = FishDataset(transforms=eval_transforms,  set_type="trainval")
```

Two `Dataset` *objects* but pointing at the **same files on disk**. They differ
only in what transforms they apply.

Then we split the *indices*:

```python
rng = np.random.RandomState(SEED)                       # SEED = 42, reproducible
shuffled_indices = rng.permutation(num_total)           # randomize the order
num_val = int(round(num_total * 0.15))                  # 15 % for val
val_indices   = shuffled_indices[:num_val].tolist()
train_indices = shuffled_indices[num_val:].tolist()
```

And wrap each half in a `Subset` pointing at the **right** underlying dataset:

```python
train_subset = Subset(trainval_augmented, train_indices)   # augmented
val_subset   = Subset(trainval_clean,     val_indices)     # clean
```

`torch.utils.data.Subset(ds, idxs)` is a thin wrapper that exposes only the
samples at `idxs` of `ds`. So:

```python
train_subset[0]  → trainval_augmented[train_indices[0]]   ← augmented
val_subset[0]    → trainval_clean[val_indices[0]]         ← clean
```

This is the **standard PyTorch pattern** for the "same data, different
transforms per split" problem.

## The data loaders

```python
trainloader = DataLoader(train_subset, batch_size=32, shuffle=True,  ...)
valloader   = DataLoader(val_subset,   batch_size=32, shuffle=False, ...)
testloader  = DataLoader(test_dataset, batch_size=32, shuffle=False, ...)
```

* **`shuffle=True` for train**: SGD-style training assumes the order of samples
  is random, otherwise the gradient steps would correlate within a class /
  group. The loader reshuffles every epoch.
* **`shuffle=False` for val and test**: evaluation order doesn't matter, but a
  deterministic order makes debugging easier (e.g. you can re-inspect "the 7th
  worst-predicted image").
* **`num_workers=2`**: spawns 2 subprocesses to pre-fetch and decode images so
  the GPU never waits on disk I/O. Colab T4 likes 2-4.
* **`pin_memory=True`**: keeps the loaded tensors in pinned (page-locked) host
  memory so the host→device copy is fast.

## Sanity check — the visualization cell

The notebook then visualizes one image from each split. Because the train
sample goes through `train_transforms`, you should see it slightly differently
each run (flipped, colour-jittered, maybe blurred). The val and test samples
should look "normal".

If the train image **looks identical** across re-runs, your seed is fixing the
augmentation RNG — that's fine, just re-run the cell with a different
`np.random.seed` to confirm augmentations are firing.
