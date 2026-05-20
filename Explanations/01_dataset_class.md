# 01 — The `FishDataset` class

> Covers Rubric 1.1 (Dataset class).

## The job of a PyTorch `Dataset`

A PyTorch `Dataset` is a class that wraps "files on disk + annotations" and
exposes them as `(input, target)` pairs to the rest of the training code. The
two methods PyTorch requires are:

* `__len__(self)` — how many items are there in total
* `__getitem__(self, idx)` — return the item at position `idx`, on demand

A `DataLoader` (built later) wraps the dataset and produces batches of
`(input, target)` pairs in parallel.

## Layout of the files on disk

```
Dataset/
├── trainval/                                                ← 825 .jpg files
│   ├── frame_sec100_2970_jpg.rf.9457e78d…cf.jpg
│   ├── frame_sec100_2970_jpg.rf.b4c300f3…bb.jpg
│   ├── ...
├── test/                                                    ← 40 .jpg files
│   ├── frame_sec103_3060_jpg.rf.127111c1…84.jpg
│   ├── ...
├── trainval.txt   ← 825 lines: "<name_without_.jpg> <fish_count>"
└── test.txt       ← 40 lines:  "<name_without_.jpg> <fish_count>"
```

A sample line from `trainval.txt`:
```
frame_sec100_2970_jpg.rf.9457e78df0b528ded6cae81bf48dfdcf 53
```
- The first field is the filename **without** the `.jpg` extension.
- The second field is the ground-truth fish count.

The same image can appear three times in `trainval/` with different `.rf.<hash>`
suffixes — those are augmented copies from Roboflow. They share the same count
(53 in the example above).

## Walking through the code

### `__init__`

```python
def __init__(self, transforms, set_type, root_dir="./Dataset"):
    assert set_type in ("trainval", "test"), ...
    self.transforms = transforms
    self.set_type = set_type
    self.root_dir = root_dir
    self.images_dir = os.path.join(root_dir, set_type)
    self.annotations_file = os.path.join(root_dir, f"{set_type}.txt")

    self.annotations = self.read_annotations()
    self.images = self.list_images()
```

Why first `read_annotations()` and only then `list_images()`?
Because `list_images()` filters the directory listing to **only** files that
have an annotation entry. This makes the dataset robust if a `.jpg` is present
on disk but missing from the .txt (or vice versa) — we silently skip it instead
of crashing later.

### `read_annotations()`

```python
with open(self.annotations_file, "r") as f:
    for line in f:
        name, count = line.strip().rsplit(" ", 1)
        annotations[name] = np.float32(count)
```

- `rsplit(" ", 1)` splits **from the right**, exactly once, so we tolerate
  spaces in filenames (there are none here, but the habit is good).
- `np.float32(count)` — the rubric explicitly says labels must be float32.
  Regression targets need to be float, and float32 is what PyTorch uses by
  default for activations.

The returned dictionary maps `"frame_sec100_..."` (no extension) → `53.0`.

### `list_images()`

```python
all_files = sorted(os.listdir(self.images_dir))
return [f for f in all_files
        if f.lower().endswith(".jpg")
        and os.path.splitext(f)[0] in self.annotations]
```

* `sorted(...)` — deterministic ordering so `Dataset[0]` is always the same
  image. Useful for debugging and for reproducible val splits.
* `os.path.splitext(f)[0]` strips the `.jpg` so it matches the dict key from
  `read_annotations()`.

### `read_image()`

```python
img = Image.open(image_path).convert("RGB")
img = img.resize((224, 224), Image.BILINEAR)
return np.array(img)
```

Three things happen here:
1. **Open the file**: `PIL.Image.open` is lazy — it doesn't load pixels until
   you call `.convert()` or `.resize()`.
2. **Force RGB**: some .jpg files can be grayscale or have an alpha channel.
   `.convert("RGB")` guarantees a `(H, W, 3)` shape.
3. **Resize to 224 × 224**: the rubric requires this. 224 × 224 is also the
   input size most ImageNet-pretrained CNNs expect, so the choice is consistent
   with the ResNet18 backbone in the model.

`BILINEAR` is a standard interpolation. `BICUBIC` would be a hair sharper but
makes no measurable difference here.

`np.array(img)` returns the image as a NumPy `uint8` array of shape
`(224, 224, 3)`. NumPy is friendly to torchvision's `ToTensor()`.

### `__getitem__()`

```python
image_name = self.images[idx]
image_path = os.path.join(self.images_dir, image_name)
image = self.read_image(image_path)
label = self.annotations[os.path.splitext(image_name)[0]]
if self.transforms is not None:
    image = self.transforms(image)
return image, np.float32(label)
```

A few subtleties:

* We read the image **from disk every time** `__getitem__` is called, not at
  `__init__`. With 825 images × ~28 KB each ≈ 23 MB, we could cache them all in
  RAM. We don't, because (a) it keeps the code simple and (b) Colab has tons of
  RAM. If training were I/O-bound we would profile and reconsider.

* `self.transforms(image)` is what converts the NumPy `uint8` array into a
  normalized PyTorch tensor, and (for the training set only) randomly applies
  augmentations. See `02_augmentations_and_split.md`.

* `np.float32(label)` is redundant (we already stored float32 in
  `read_annotations`), but it's defensive — if anyone changes the storage type
  later, the API contract still holds.

## What does one item look like coming out?

After the transform pipeline runs:

```python
ds = FishDataset(transforms=eval_transforms, set_type="trainval")
img, target = ds[0]
print(type(img), img.shape, img.dtype)     # torch.Tensor torch.Size([3, 224, 224]) torch.float32
print(type(target), target)                # numpy.float32 53.0
```

When the `DataLoader` collates a batch of 32, that becomes:

```python
images:  torch.float32, shape (32, 3, 224, 224)
targets: torch.float32, shape (32,)
```

which is exactly what the model and loss function expect.
