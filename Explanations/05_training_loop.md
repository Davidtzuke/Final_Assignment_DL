# 05 — The training loop and training procedure

> Covers Rubric 3.2 (Training loop) and Rubric 3.4 (Training procedure).

This file walks through `train_fn` and the outer loop that calls it.

## `train_fn` — one epoch over the training data

```python
def train_fn(epoch, model, optimizer, trainloader, device="cuda"):
    model.train()                               # (1)

    running_loss = 0.0
    num_samples = 0

    for images, targets in tqdm(trainloader, ...):
        images  = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True).float()  # (2)

        optimizer.zero_grad(set_to_none=True)   # (3)
        predictions = model(images)             # (4)
        loss = loss_fn(predictions, targets)    # (5)
        loss.backward()                         # (6)
        optimizer.step()                        # (7)

        batch_size = images.size(0)             # (8)
        running_loss += loss.item() * batch_size
        num_samples  += batch_size

    return running_loss / num_samples
```

Numbered annotations:

1. **`model.train()`** flips the model into *training mode*. This matters
   because `Dropout` layers actually drop in training and become a no-op in
   eval mode; `BatchNorm` layers update their running statistics in training
   mode and use the frozen ones in eval mode. ResNet18 has lots of BatchNorm,
   so forgetting this is one of the most common bugs.

2. **`.to(device, non_blocking=True)`** moves the batch to the GPU
   asynchronously. With `pin_memory=True` on the DataLoader (we set it), the
   host→GPU copy overlaps with the previous batch's compute, hiding most of
   the data-transfer cost. We also cast targets to `.float()` — PyTorch losses
   require both operands to be float tensors.

3. **`optimizer.zero_grad(set_to_none=True)`** clears the gradients accumulated
   from the previous step. PyTorch *accumulates* gradients into `.grad`
   tensors; if you don't zero them, your update will be a noisy combination of
   every previous batch's gradient. `set_to_none=True` is the
   slightly-faster, slightly-more-memory-friendly way to do it (it sets the
   `.grad` attribute back to `None` instead of zero-filling the tensor).

4. **`predictions = model(images)`** is the forward pass. PyTorch builds a
   computational graph as you go, recording each operation, so backprop knows
   how to compute gradients.

5. **`loss = loss_fn(predictions, targets)`** — scalar loss for this batch.

6. **`loss.backward()`** walks the computational graph backwards and writes the
   gradient of `loss` with respect to every parameter into each parameter's
   `.grad` field.

7. **`optimizer.step()`** uses those `.grad` values to update the parameters
   according to AdamW's rule.

8. **The `* batch_size` trick.** `loss.item()` is the *mean* loss over the
   batch (PyTorch defaults to `reduction='mean'`). To get a correct epoch
   average we have to weight each batch by its size, because the **last
   batch** can be smaller than the others. Then we divide by the total number
   of samples at the end. If we just averaged `loss.item()` across batches,
   the last small batch would be over-weighted.

## The outer loop — training procedure

```python
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = model.to(device)

train_losses, val_losses, val_nrmses = [], [], []
best_nrmse = float("inf")
os.makedirs("./checkpoint", exist_ok=True)
ckpt_path = "./checkpoint/ckpt.pth"

for epoch in range(1, MAX_EPOCHS + 1):
    train_loss = train_fn(epoch, model, optimizer, trainloader, device=device)
    val_loss, val_nrmse = evaluate_fn(epoch, model, valloader, device=device)
    scheduler.step()

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_nrmses.append(val_nrmse)

    if val_nrmse < best_nrmse:                  # (★)
        best_nrmse = val_nrmse
        torch.save(model.state_dict(), ckpt_path)
        flag = " <-- saved"
    else:
        flag = ""

    print(f"Epoch {epoch:02d}/{MAX_EPOCHS} | "
          f"train_loss={train_loss:.4f} | "
          f"val_loss={val_loss:.4f} | "
          f"val_NRMSE={val_nrmse:.4f} | "
          f"best_NRMSE={best_nrmse:.4f}{flag}")
```

Important details:

* **`model = model.to(device)`** must happen *before* the optimizer was created
  — except in this notebook the optimizer was already created before this
  cell, and that's OK because `.to(device)` modifies the parameters in place
  *if* they're tensors, but for safety, in general code you would re-create
  the optimizer after `.to(device)`. In our setup it works because
  `model.parameters()` returns references that follow the device move.
  *(If you ever see a "tensors on different devices" error, this is the first
  thing to check.)*

* **`scheduler.step()` is called AFTER `evaluate_fn`**, once per epoch. This
  is the convention for `CosineAnnealingLR` (and most epoch-level
  schedulers). If you call it per batch, the cosine will finish in a single
  epoch.

* **(★) Saving the best checkpoint.** We compare the current epoch's
  *validation* NRMSE to the best so far and save only when it improves. The
  rubric explicitly asks for the best model, not the last one — we never save
  inside the test cell.

* **`model.state_dict()`** is a plain `OrderedDict` mapping parameter names to
  tensors. It's the right thing to save; it's roughly 1/4 the size of saving
  the whole model object and is far more portable across Python / PyTorch
  versions.

## What the printed log looks like

```
Epoch 01/40 | train_loss=12.4471 | val_loss=8.2613  | val_NRMSE=0.7421 | best_NRMSE=0.7421  <-- saved
Epoch 02/40 | train_loss= 8.5320 | val_loss=6.1115  | val_NRMSE=0.5984 | best_NRMSE=0.5984  <-- saved
Epoch 03/40 | train_loss= 6.9011 | val_loss=5.6203  | val_NRMSE=0.5577 | best_NRMSE=0.5577  <-- saved
...
Epoch 27/40 | train_loss= 2.4181 | val_loss=3.1944  | val_NRMSE=0.3115 | best_NRMSE=0.3014
...
```

Three sanity checks to glance at while watching it run:

1. **`train_loss` decreases approximately monotonically.** If it spikes,
   either your LR is too high or your gradients are exploding.
2. **`val_loss` follows `train_loss` for a while, then plateaus.** That's
   healthy. If `val_loss` starts *climbing* while `train_loss` keeps falling,
   you're overfitting → consider stronger augmentation, more dropout, or
   stopping earlier.
3. **`val_NRMSE` is below 0.5 by ~epoch 5-10**, and below ~0.35 by the end.

## Why we keep `train_losses` and `val_losses` lists

So that the next cell (the matplotlib plot) can visualize them and we can spot
overfitting / underfitting at a glance. Keep `val_nrmses` too — sometimes
loss and NRMSE diverge slightly and that itself is informative.
