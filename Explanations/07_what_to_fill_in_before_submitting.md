# 07 — What to fill in before submitting

The code in `Assignment.ipynb` is complete. There are a few **administrative**
items you still need to fill in by hand before submitting.

## 1. Team information (cell 1)

Open `Assignment.ipynb`, find the very first markdown cell that says:

```
Team composition and percentages:
1. <First name> <Last name> <student number>
   - <contribution percentage>
2. ...
```

Replace each `<...>` placeholder with real values. The percentages **must sum
to 100 %** and ideally be equal — anything else triggers the relative-grading
formula at the top of the notebook.

## 2. Read the motivation cells

There are three "Motivate your choices" markdown cells near the end of the
notebook. We've already filled them in with the actual reasoning behind the
code:

* Rubric 1 motivation (data / augmentations / splitting)
* Rubric 2 motivation (model)
* Rubric 3 motivation (optimizer / loss / schedule / epochs / metric)

**Read them carefully and rewrite them in your own words.** The graders are
checking that the team *understood* the choices, not that someone (us, AI,
ChatGPT…) typed them. Same content, your voice. Feel free to add a sentence
about something you tested and didn't like.

## 3. Run the notebook end-to-end on Colab

See [`00_running_on_colab.md`](00_running_on_colab.md). The rubric says: even
if every component is implemented correctly, the grade is capped at 4 if the
whole pipeline does not run. So before submitting, do a clean
**Runtime → Restart and run all** and make sure:

* No cell errors out.
* The training cell prints one line per epoch and a "Training complete" line
  at the end.
* The loss plot displays.
* The final test cell prints `Test score for the model is: <something
  below 0.5>`.

## 4. Things you should NOT change before submitting

* The "Setup Instructions" markdown cell, the Drive-mount cell, the `chdir`
  cell, the rubric markdown cells — those are part of the original assignment
  template and should stay.
* The `import` cell and the `SEED = 42` line — keep the seed for
  reproducibility.

## 5. Things you might want to tweak

* `MAX_EPOCHS` — if your test NRMSE looks borderline, try `MAX_EPOCHS = 60`.
* `VAL_FRACTION` — 0.15 is reasonable, but `0.10` gives you more training data.
* The augmentation strengths (the `0.2`s in `ColorJitter`) — making them
  smaller can help if the model underfits.

## 6. Final check — what should be in the submitted zip / file

If the assignment asks for a single notebook, all you need is the
**executed** `Assignment.ipynb` (with cell outputs visible). The
`Dataset/` folder, `counting.png`, and the `checkpoint/ckpt.pth` file do
**not** need to be submitted unless the assignment explicitly requests them.

> ⚠️ Do **not** include this `Explanations/` folder in the submission — it
> was meant as a study guide for the team, not as part of the deliverable.
