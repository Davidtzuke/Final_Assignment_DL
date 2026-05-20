# 00 — Running the notebook on Google Colab

Yes, this assignment is meant to run on **Google Colab** with a free T4 GPU. The
notebook already has Drive-mount and `chdir` cells set up. Here's what to do
end-to-end.

## 1. Upload the assignment folder to Drive

1. On your laptop, locate the unzipped folder (the one containing
   `Assignment.ipynb`, the `Dataset/` directory and `counting.png`).
2. Go to **drive.google.com** → sign in with your account.
3. Inside **My Drive**, create a folder called `DL_Notebooks` if it doesn't
   already exist.
4. Drag the assignment folder (rename it `FinalAssignment` to match the path in
   the notebook) into `DL_Notebooks/`.

The final layout on Drive must look exactly like this:

```
My Drive/
└── DL_Notebooks/
    └── FinalAssignment/
        ├── Assignment.ipynb
        ├── counting.png
        ├── checkpoint/          ← created/used by the training cell
        └── Dataset/
            ├── License.txt
            ├── trainval.txt
            ├── test.txt
            ├── trainval/        (825 .jpg files)
            └── test/            (40 .jpg files)
```

> ⚠️  The `chdir()` cell inside the notebook hard-codes the path
> `/content/drive/MyDrive/DL_Notebooks/FinalAssignment`. If you put the folder
> somewhere else on Drive, edit that cell.

## 2. Open the notebook in Colab

* Right-click `Assignment.ipynb` in Drive → **Open with → Google Colaboratory**.
* If "Colaboratory" doesn't appear, click **Connect more apps** and install it
  once.

## 3. Switch the runtime to a T4 GPU

* Top menu: **Runtime → Change runtime type → Hardware accelerator → T4 GPU →
  Save**.
* In the top-right of the notebook, click **Connect**. After a few seconds it
  should show "Connected — T4".

## 4. Run the notebook top-to-bottom

* `Runtime → Run all` (or press `Ctrl/Cmd+F9`).
* The first cell installs packages (`scikit-image`, `torchview`, …). It takes
  ~30 seconds.
* The second code cell mounts Google Drive — Colab will pop up a
  permissions window. Click through and authorize.
* The `chdir` cell sets the working directory.

From then on:

| Cell                              | What happens                  | Approx time on T4 |
|-----------------------------------|-------------------------------|--------------------|
| Imports                           | nothing visible               | seconds            |
| Dataset class + augmentations     | nothing visible               | seconds            |
| Dataloaders                       | prints set sizes              | seconds            |
| Image visualization               | 3-panel matplotlib            | seconds            |
| Model + torchview                 | prints model + draws graph    | ~10 s              |
| Training loop (40 epochs)         | prints one line per epoch     | **~5-10 min**      |
| Loss plot                         | matplotlib                    | seconds            |
| Test cell                         | prints test NRMSE             | seconds            |

You should see the **Test NRMSE** at the very end. The target is `< 0.5`.

## 5. Running locally instead (optional)

If anyone on the team wants to run it locally (faster iteration when changing
the model), you only need to skip two cells:

* **Skip** `from google.colab import drive; drive.mount(...)`
* **Edit** the `chdir(...)` cell to point at your local extracted folder.

Everything else (CUDA detection, T4-or-CPU device selection, model, training)
works unchanged. Without a GPU, 40 epochs on CPU takes ~1–2 hours, which is
why Colab is recommended.

## 6. Common pitfalls

* **`FileNotFoundError: ./Dataset/trainval/...`** — your working directory is
  wrong. Re-run the `chdir` cell and check `print(getcwd())` shows the
  `FinalAssignment` folder.
* **`RuntimeError: CUDA out of memory`** — somebody hogged the GPU; restart the
  runtime (`Runtime → Restart runtime`).
* **Drive runs out of space when saving the checkpoint** — the checkpoint is
  only ~45 MB, so this is rare. Empty your Drive trash if it complains.
* **Colab disconnects after ~12 h of inactivity** — training only takes 5-10
  minutes, so this should never bite you, but don't close the browser tab while
  training.

## 7. Submitting

* When everything has been run successfully, the notebook stores all outputs
  (loss values, NRMSE, plots) inline.
* In Colab: **File → Download → Download .ipynb** to get the executed notebook
  off Drive.
* Submit that downloaded `Assignment.ipynb`. Make sure cell 1 has your team's
  names / student numbers / contribution percentages filled in.
