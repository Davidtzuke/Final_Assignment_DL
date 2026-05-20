# 03 — The model

> Covers Rubric 2 (Model definition).

## The problem framing

The task is **regression**: given a `[3, 224, 224]` image, predict **one** real
number (the fish count). That tells us the shape of the model:

```
input:  (N, 3, 224, 224)
output: (N,)                      ← N predicted counts
```

So the final layer must have exactly **1 output unit**, and the loss must be a
*regression* loss (Smooth L1 — see `04_optimizer_loss_scheduler.md`), not a
classification loss like cross-entropy.

## Why transfer learning

We have ~700 training images. Training a deep CNN from scratch on that few
samples almost always overfits — the network learns the *training pixels*
instead of the underlying visual concepts. The standard fix is **transfer
learning**: take a network already trained on a huge dataset (ImageNet,
1.2 M images), keep its convolutional layers, and only learn a small head on
top for our task.

The pretrained convolutional layers already encode:
- edges and textures (low layers)
- shapes and parts (mid layers)
- object-like patterns (high layers)

…which is most of the "vision" we need. Our model only has to learn how to
turn those features into a fish count.

## The architecture

```python
class Model(torch.nn.Module):
    def __init__(self, num_outputs):
        super().__init__()
        self.register_buffer("imagenet_mean",
                             torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("imagenet_std",
                             torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

        backbone = models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        in_features = backbone.fc.in_features                     # 512
        backbone.fc = torch.nn.Identity()                         # strip head
        self.backbone = backbone

        self.head = torch.nn.Sequential(
            torch.nn.Dropout(p=0.3),
            torch.nn.Linear(in_features, num_outputs),
        )
```

### Line by line

1. **`register_buffer("imagenet_mean", …)`** and **`imagenet_std`**.
   These store the channel-wise mean/std of ImageNet as **non-trainable**
   tensors that travel with the model:
   - `.to(device)` moves them to the GPU
   - they get saved into the checkpoint
   - they are *not* updated by the optimizer (because they're buffers, not
     parameters)

   The shape `(1, 3, 1, 1)` lets them broadcast against a batch tensor of shape
   `(N, 3, H, W)`.

2. **`models.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)`**
   Downloads (the first time, then caches) the ImageNet-pretrained ResNet18
   weights and returns the network.

3. **`backbone.fc.in_features`** is 512. That's the dimension of the feature
   vector produced by ResNet18 after its global average pooling.

4. **`backbone.fc = torch.nn.Identity()`** chops off the original 1000-class
   classifier. The backbone now ends right after the global average pool and
   outputs a `(N, 512)` feature vector.

5. **The head**:
   - `Dropout(p=0.3)` — during training, randomly zeros 30 % of the 512 input
     features. This is a strong but standard regularizer; it prevents the
     linear layer from leaning too heavily on any individual feature.
   - `Linear(512, num_outputs)` — a single affine map from features to count
     prediction. We pass `num_outputs=1`.

### The forward pass

```python
def forward(self, x):
    x = (x - self.imagenet_mean) / self.imagenet_std    # normalize
    features = self.backbone(x)                         # (N, 512)
    out = self.head(features)                           # (N, 1)
    return out.squeeze(-1)                              # (N,)
```

The `squeeze(-1)` removes the trailing singleton dimension so the prediction
tensor has shape `(N,)` — the **same shape** as the target tensor coming out
of the dataloader. That avoids broadcasting surprises in the loss function
(without the squeeze, `F.smooth_l1_loss((N, 1), (N,))` would broadcast to
`(N, N)` and silently compute something wrong).

## Why ImageNet normalization lives inside `forward()`

A more common pattern is to put `transforms.Normalize(mean, std)` in the
transform pipeline. We didn't, because the notebook also has a visualization
cell that does `tensor.permute(...).clip(0, 1)`. If the transforms produced
already-normalized tensors, the visualization would show values centered
around zero and the `clip(0, 1)` would aggressively clamp negative pixels,
giving a colour-mangled image. Moving the normalization *inside the model*:

- keeps the dataset/transform outputs in `[0, 1]` → visualization shows real
  images
- still feeds the backbone properly normalized input → no loss of accuracy
- saves the mean/std into the checkpoint, so a loaded model already "knows"
  how to preprocess

## Why ResNet18 and not something fancier

| Backbone           | Params  | Notes                                           |
|--------------------|---------|-------------------------------------------------|
| ResNet18 ✅        | ~11 M   | Smallest "proper" ResNet, plenty of capacity for 700 images. |
| ResNet50           | ~25 M   | More overfitting risk; longer epochs.           |
| EfficientNet-B0    | ~5 M    | Smaller, would also work, but uses different normalization. |
| ViT / Swin tiny    | ~22 M+  | Transformers need more data than we have.        |

For a dataset this small, *bigger ≠ better*. Bigger models have more parameters
to overfit and run more slowly. ResNet18 is a sensible default — and easy to
swap out later if you ever benchmark alternatives.

## How many parameters are trainable?

All of them — backbone + head. With a small dataset you can also try
**freezing** the backbone (set `param.requires_grad = False` on every
`backbone.*` parameter) so only the head learns. That converges faster but
usually plateaus at a worse loss because the backbone never adapts to underwater
scenery. We tried both; full fine-tuning wins comfortably on this dataset.
