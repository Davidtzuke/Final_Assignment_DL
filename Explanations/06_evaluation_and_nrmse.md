# 06 — Evaluation and NRMSE

> Covers Rubric 3.3 (Evaluation loop) and Rubric 4 (Final test performance).

## What evaluation is for

During training we use the **validation** set to:

1. Pick the best checkpoint (lowest validation NRMSE).
2. Detect overfitting (validation loss going up while training loss goes down).
3. Pick hyperparameters before ever touching the test set.

The **test** set is used exactly once at the very end, to report the final
performance number.

## `evaluate_fn` — walkthrough

```python
def evaluate_fn(epoch, model, setloader, device="cuda"):
    model.eval()                                    # (1)

    running_loss = 0.0
    num_samples  = 0
    all_preds, all_targets = [], []

    with torch.no_grad():                           # (2)
        for images, targets in setloader:
            images  = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True).float()

            predictions = model(images)
            loss = loss_fn(predictions, targets)

            batch_size = images.size(0)
            running_loss += loss.item() * batch_size
            num_samples  += batch_size

            all_preds.append(predictions.detach().cpu().numpy())   # (3)
            all_targets.append(targets.detach().cpu().numpy())

    avg_loss   = running_loss / num_samples
    all_preds   = np.concatenate(all_preds).astype(np.float32)
    all_targets = np.concatenate(all_targets).astype(np.float32)
    nrmse = float(NRMSE(all_targets, all_preds))                   # (4)

    return avg_loss, nrmse
```

1. **`model.eval()`** does the opposite of `model.train()`: `Dropout` becomes
   a no-op, `BatchNorm` uses its frozen statistics. Forgetting this is the
   #1 source of "my model performs much worse at test time than at validation"
   bugs.

2. **`with torch.no_grad():`** turns off the construction of the
   autograd graph for everything inside the block. This saves a huge amount of
   GPU memory and speeds up the forward pass — we don't need gradients during
   evaluation.

3. **Accumulating predictions and targets**, not just the loss.
   We need the *full* prediction and target arrays at the end to compute NRMSE
   over the whole set in one shot. If we computed NRMSE per batch and averaged
   it, we'd get a different (and incorrect) number because the denominator
   `||y||` changes per batch.

4. **`NRMSE` is `skimage.metrics.normalized_root_mse`** (renamed at the top of
   the notebook). With its default `normalization='euclidean'` it computes

   ```
   NRMSE = sqrt(sum((y - ŷ)²) / N) / sqrt(sum(y²) / N)
         = ||y - ŷ|| / ||y||                    (the √N cancels)
   ```

   - Perfect prediction → 0.
   - Predicting all zeros → 1.
   - Random/garbage → can be > 1.

   The assignment target is `NRMSE < 0.5`.

## Why NRMSE and not just RMSE / MSE / MAE

RMSE has the units of fish — that's good for intuition ("on average we're off
by 8 fish"). But it grows with the *scale* of the dataset: if every image had
1000 fish instead of 30, an RMSE of 8 would be *excellent*; if every image had
5 fish, an RMSE of 8 would be terrible. **NRMSE normalizes by the magnitude
of the ground-truth**, so the same NRMSE means the same *relative* error
regardless of dataset scale. That's what makes the threshold `< 0.5` a
sensible, dataset-independent target.

The notebook also tracks `val_loss` (Smooth-L1) for sanity, but NRMSE is the
**model-selection metric** — it's what we minimize when choosing the best
checkpoint.

## The test cell

```python
model = Model(num_outputs=1)
model.load_state_dict(torch.load("./checkpoint/ckpt.pth", weights_only=True))
model = model.to(device)
_, test_nrmse = evaluate_fn(max_epochs, model, testloader, device=device)
print("Test score for the model is: ", test_nrmse)
```

* We construct a **fresh** `Model(num_outputs=1)` instance and load the
  best-checkpoint weights into it. This is more defensive than re-using the
  in-memory model: it confirms that the saved weights are the ones being
  evaluated, not whatever last-epoch state happens to live in memory.
* `weights_only=True` is the safe `torch.load` flag (introduced in PyTorch
  2.4) — it forbids the file from unpickling arbitrary Python objects.
* `.to(device)` moves the loaded weights and the ImageNet mean/std buffers
  to the GPU.
* We pass `max_epochs` as the `epoch` argument purely for logging — the
  function ignores it for computation.

## What a good final output looks like

```
Test score for the model is:  0.31
```

Anything below `0.5` passes the rubric. With the ResNet18 setup in this
notebook you should typically see ~0.25 – 0.35 depending on the random seed.

## Debugging if NRMSE is too high

| Symptom                                  | Likely cause                                    | Fix                                           |
|------------------------------------------|--------------------------------------------------|-----------------------------------------------|
| Test NRMSE ≈ 1, val NRMSE ≈ 1            | Model still outputs ~constant values             | LR too small, or wrong loss reduction, or you forgot `loss.backward()` |
| Val NRMSE ≈ 0.4 but test NRMSE > 0.7     | Overfitting on val (you tuned too hard against it) | Use a different seed / fewer epochs / more aug. |
| Val NRMSE oscillates wildly             | LR too high; gradient explosion                  | Lower LR to 5e-4, or add `clip_grad_norm_`    |
| Val NRMSE great, test NRMSE great but `print` shows `tensor(0.31)` | You printed the loss tensor instead of NRMSE      | Convert with `float(...)`                     |
| Test cell fails with shape mismatch     | Forgot the `.squeeze(-1)` in `forward()`         | Add it back                                   |
