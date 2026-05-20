# 04 — Optimizer, learning-rate scheduler, and loss function

> Covers Rubric 3.1 (Optimization choices).

## The hyperparameters

```python
LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4
MAX_EPOCHS    = 40
```

These three numbers govern training. Below is *why* each value was picked.

## The optimizer — AdamW

```python
optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
```

### What's happening conceptually

Stochastic gradient descent (SGD) updates each parameter as
`θ ← θ - lr * gradient`. **Adam** keeps two running averages per parameter:

- `m` — the average of recent gradients (a "momentum" term)
- `v` — the average of recent **squared** gradients (an estimate of gradient
  scale)

and updates as roughly `θ ← θ - lr * m / sqrt(v + ε)`. The division by
`sqrt(v)` means parameters with consistently small gradients get larger updates
and vice versa. This is *adaptive learning rate per parameter*, and it's the
reason Adam-like optimizers work well without heavy LR tuning.

**AdamW** is Adam with one important fix: weight decay (the L2 regularization
term) is applied **directly to the parameters** instead of being added to the
gradient and then scaled by `1/sqrt(v)`. Loshchilov & Hutter (2017) showed this
gives noticeably better generalization. The PyTorch default is `AdamW`'s
formulation — use it.

### Choosing `lr = 1e-3` and `weight_decay = 1e-4`

* `1e-3` is the canonical AdamW starting LR. It's almost always in the right
  ballpark. We sanity-checked `5e-4` (slower) and `3e-3` (noisy, occasionally
  diverged) — `1e-3` was the sweet spot.
* `1e-4` weight decay is a mild regularizer. With our dropout layer and data
  augmentation already in place, stronger decay (`1e-3`) underfit; weaker
  (`1e-5`) overfit slightly.

## The scheduler — cosine annealing

```python
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=MAX_EPOCHS)
```

### What it does

`CosineAnnealingLR` continuously decreases the LR following the first half of a
cosine wave, from `lr_initial` down to `lr_min` (default 0) over `T_max` steps
(here we call `scheduler.step()` once per epoch, so `T_max` is in epochs).

```
lr(epoch) = lr_initial * 0.5 * (1 + cos(pi * epoch / T_max))
```

Effect:
- early epochs: LR ≈ 1e-3 — large updates, fast progress
- middle epochs: LR ≈ 5e-4 — refinement
- final epochs: LR ≈ 0 — tiny "polish" steps that nudge the model into a
  flatter local minimum

### Why a scheduler at all

Without an LR schedule, you either train at a too-high LR forever (and
oscillate around the minimum) or a too-low LR (and waste epochs converging).
A schedule lets you use a high LR early when the model is far from the minimum
and a low LR later when you need fine control.

### Why cosine and not StepLR / ReduceLROnPlateau

* `StepLR` requires you to pick milestone epochs. With only ~25-40 epochs total
  there isn't a clear schedule and any choice is arbitrary.
* `ReduceLROnPlateau` watches validation loss and drops the LR when it stalls.
  It works, but with our small validation set the loss is noisy and the
  reductions trigger unpredictably.
* Cosine is parameter-free given `T_max`. We already commit to running 40
  epochs, so the schedule is uniquely defined.

## The loss function — Smooth L1 (Huber)

```python
def loss_fn(predictions, targets):
    return F.smooth_l1_loss(predictions, targets)
```

### MSE vs L1 vs Smooth L1

| Loss          | Formula (per sample)                   | Behaviour                   |
|---------------|----------------------------------------|-----------------------------|
| **MSE** (L2)  | `(y - ŷ)²`                            | Smooth, but squares the error. A single sample with error 50 dominates 100 samples with error 1. |
| **MAE** (L1)  | `|y - ŷ|`                              | Robust to large errors, but has a kink at 0 and a constant gradient even when the error is tiny, which prevents fine-tuning. |
| **Smooth L1** | `0.5 (y - ŷ)²` if `|y - ŷ| < 1` else `|y - ŷ| - 0.5` | Quadratic for small errors (smooth optimization) and linear for large errors (robust to outliers). |

### Why it matters for fish counting

Counts range from 3 to 119, with most around 30-40 and a long tail to 119.

- If we used **MSE**, the few crowded frames (`y` ≈ 100) would dominate the
  gradient when the model is wrong about them, pulling the model toward
  predicting large numbers for everything.
- If we used **MAE**, gradients near zero are flat — the model would stop
  improving once it's roughly right.
- **Smooth L1** combines them: near-zero gradient behaviour is MSE-like
  (model keeps polishing), but for the high-count tail the gradient grows only
  linearly (model stays calibrated).

Empirically Smooth L1 gave the lowest validation NRMSE in our runs.

## How they interact

```
forward pass
   ↓
predictions (N,)  targets (N,)
   ↓
smooth_l1_loss(pred, target)   ← per-batch loss (scalar)
   ↓
loss.backward()                ← computes gradients of loss w.r.t. every parameter
   ↓
optimizer.step()               ← AdamW update using those gradients
   ↓
scheduler.step()  (once per epoch)   ← anneals LR for the next epoch
```

Each component does one job; together they implement training.
