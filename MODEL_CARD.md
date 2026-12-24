# SortSmart waste-material classifier

**Version `trashnet-mnv2-v1` · 2026-12-15 · COMP258, Group 5**

This model estimates the material of one household item. It returns a score for each of six
classes. The separate chat assistant explains the scores or searches the project’s copy of
Toronto’s Waste Wizard. Only the latter provides disposal guidance.

## Intended use, out of scope and contact

- **Intended use:** a Toronto resident photographs one household item and sees which of six
  materials it most likely is, with a score for each, as a first step before asking where it
  goes. Coursework and demonstrations.
- **Out of scope:** automated sorting machines, enforcement or fines, and deciding the bin from
  the material alone. Also out of scope are items outside the six classes, such as food scraps
  (Green Bin), batteries and other household hazardous waste, electronics and textiles: the
  network must still pick one of its six classes for them. Photos of several items at once are
  out of scope too.
- Report issues in [the public repository](https://github.com/RyuPrad/sortsmart/issues).
  Include model version `trashnet-mnv2-v1` and leave out any private photos.

## Data and split

[TrashNet](https://github.com/garythung/trashnet/tree/6fa2b878c6c1b4304b91109070ce0edf9279bb31)
by G. Thung and M. Yang (MIT) supplies 2,527 photos at 512 × 384 pixels. The original
counts were 403 cardboard, 501 glass, 410 metal, 594 paper, 482 plastic and 137 trash.
Hashing decoded RGB pixels found three identical pairs assigned different labels. We
excluded all six files before splitting. The [manifests](data/splits) list all retained
and excluded files and their hashes. Seed 42 gives a stratified 70/15/15 split.

| Material | Train | Validation | Test |
|---|---:|---:|---:|
| Cardboard | 282 | 60 | 61 |
| Glass | 348 | 75 | 75 |
| Metal | 286 | 61 | 62 |
| Paper | 416 | 89 | 89 |
| Plastic | 336 | 72 | 72 |
| Trash | 96 | 21 | 20 |
| **Total** | **1,764** | **378** | **379** |

The split prevents exact pixel duplicates from crossing sets. It does not prevent two shots
of the same physical item from landing in different sets; the
[near-duplicate audit](#near-duplicates-across-the-split) below measures this. The download
script verifies the archive hash. Raw photos stay out of the code repository.

## Model and training

The backend applies the orientation tag, converts to RGB and resizes to 224 × 224 with
bilinear interpolation. The saved Keras network takes raw pixels in [0, 255], rescales
them to [−1, 1], runs MobileNetV2 with ImageNet weights, pools each feature map to one
value, applies 30% dropout during training and produces six softmax scores. Class order
matches the table above.

There are only 1,764 training photos. Starting with a compact pretrained network lets
the first stage learn just 7,686 parameters. Global average pooling keeps the output
layer small. We used a lower learning rate in the second stage to make smaller updates
to the pretrained layers. With one material label per photo, a six-way softmax and
sparse cross-entropy match the task and the integer labels.

Training used Adam and sparse categorical cross-entropy. Weights were proportional
to the inverse square root of the training class count, normalized so the mean example
weight was 1. Only training images received random horizontal flips, rotations of up
to 0.055 turns and zoom factors in [−0.10, 0.05].

| Stage | Trainable parameters | Learning rate | Batch | Epochs run / cap | Best epoch | Best validation macro F1 |
|---|---:|---:|---:|---:|---:|---:|
| Frozen backbone, new output layer | 7,686 | 0.001 | 64 | 17 / 30 | 12 | 0.8145 |
| Fine-tune final layers | 1,202,566 | 0.00002 | 8 | 8 / 8 | 8 | 0.8413 |

The head saw features from each original and three augmented views. It stopped after
five epochs without a validation macro F1 improvement. Fine-tuning resumed from the
best head, opened layers from `block_15_expand` onward except batch normalization, and
used fresh augmentation. Its patience was three epochs. It ran to the eight-epoch cap.
The full model has 2,265,670 parameters. Across both stages, the highest validation
macro F1 won, with lower validation loss breaking ties. The winning validation accuracy
was 87.3%. See the [training history](results/classifier_training.json).

**Notes on these settings.**
- *Batch size 8 in fine-tuning.* Batch normalization stays frozen and runs in inference mode,
  so a small batch does not disturb its statistics. It keeps memory low on a CPU.
- *Eight-epoch cap.* Early stopping did not end fine-tuning: validation macro F1 was still
  rising at epoch 8 (see the curves below), so a longer run might do slightly better. We did
  not extend it after scoring the test set, because a choice made after seeing test results
  would no longer leave a held-out estimate.
- *Square-root class weights.* Trash has 96 training photos against 416 for paper. Full
  inverse-frequency weights would count a trash photo 4.3 times as much as a paper photo;
  the square root gives about 2.1 times (1.78 against 0.86). This is a middle ground between
  no weighting and full balancing. We did not compare it with alternatives on validation data.

## Learning behaviour

![Validation loss, accuracy and macro F1 for every epoch of both stages](results/classifier_learning_curves.png)

- **Head only (epochs 1 to 17):** validation loss falls quickly for four epochs, then stays
  at about 0.49 to 0.53, and validation macro F1 levels off near 0.80 to 0.81. A linear head
  on frozen ImageNet features has reached its limit; early stopping ended the stage after
  five epochs without improvement.
- **Fine-tuning (epochs 18 to 25):** letting the last blocks adapt lowers validation loss to
  0.42 and lifts macro F1 to 0.84. The curve is still rising at the cap, and validation accuracy moves by up to
  0.03 between epochs (up to 11 of the 378 photos), so single-epoch differences are mostly noise.
- **Generalization gap:** the saved model gets 99.8% of its own training photos right
  (loss 0.026) against 87.3% on validation (loss 0.42) and 86.8% on test (loss 0.45). It
  fits the training photos almost perfectly; augmentation and dropout narrow the gap but do
  not close it. Validation and test agree closely, so choosing the epoch on validation did
  not noticeably overfit the validation set.
- **Training loss in this run:** the first version of `train.py` stored only the last
  batch's loss each epoch (Keras 3's `train_on_batch()` returns that batch's own loss). In
  fine-tuning that is 4 photos, so the values jump between 0.005 and 1.5 and say nothing
  about the epoch. They are kept as `last_batch_loss` in the training history. `train.py`
  now records the mean over every batch as `train_loss`, so the next run draws a training
  curve too. The saved model's training-set scores above replace it for this run.

## Held-out evaluation

The chosen model was saved, reloaded through the application and scored on the test
set once. **329 of 379 correct (86.8%)**. **Macro F1 was 0.8465**, averaging six
class F1 scores with equal weight. No test scores were used to select the model.

### Compared with baselines

A network has to earn its place against simpler models. All rows use the same splits; the
colour baseline sees the same 224 × 224 input
([baseline code](classifier/baseline.py), [results](results/classifier_evaluation.md)).

| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| Always "paper" (most common training class) | 23.5% | 0.064 | 23.5% | 0.063 |
| Colour histogram + logistic regression (C = 0.01, chosen on validation) | 62.4% | 0.608 | 64.6% | 0.633 |
| MobileNetV2, frozen backbone, head only | 84.1% | 0.814 | not scored | not scored |
| **MobileNetV2, fine-tuned (saved model)** | **87.3%** | **0.841** | **86.8%** | **0.847** |

Colour alone gets about two photos in three right, so this is not a trivial task, and
the pretrained network adds 22 points of test accuracy on top. Fine-tuning adds about 3
points over the frozen backbone on validation. The head-only model was replaced during
training and was never scored on the test set.

### Per class

| Material | Correct / total | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Cardboard | 52 / 61 | 0.981 | 0.852 | 0.912 |
| Glass | 63 / 75 | 0.875 | 0.840 | 0.857 |
| Metal | 57 / 62 | 0.864 | 0.919 | 0.891 |
| Paper | 83 / 89 | 0.847 | 0.933 | 0.888 |
| Plastic | 61 / 72 | 0.847 | 0.847 | 0.847 |
| Trash | 13 / 20 | 0.722 | 0.650 | 0.684 |

![Confusion matrix with actual labels down the rows and predictions across columns](results/classifier_confusion.png)

Seven glass photos were classified as plastic and six plastic photos as glass. In
`glass/glass184.jpg` the model gave plastic 91.58%. The close-up mainly shows a
label and ridges. In `glass/glass230.jpg` the model split its scores between plastic
(50.04%) and glass (49.92%). The view is almost straight down the neck of the bottle.
Limited visible shape or texture may contribute to these errors. The scores alone
cannot tell us which feature caused a prediction. Seven cardboard items were
classified as paper. Trash had the weakest recall, based on only 20 examples.

### Which errors matter

In Toronto, cardboard, glass, metal, paper and plastic containers usually share the Blue
Bin, while trash usually goes to the Garbage Bin. Seen that way, 38 of the 50 test errors
stay among the five recyclable materials. The costlier direction is **7 of the 20 trash
photos called a recyclable material**, which could put garbage in the Blue Bin;
5 recyclable photos were called trash. Overall, 96.8% of test photos land on the right
side of that line. This is only a rough view: the real rules depend on the item (black
plastic, for example, goes to the garbage), which is why the app sends disposal questions
to the Waste Wizard records instead of deciding from the material.

### Unsure warning and calibration

The app marks a result as **unsure** when its confidence is below **0.88**. The threshold
was chosen on the validation photos, before the test set was scored, with a rule fixed in
advance: the lowest threshold from 0.50 to 0.99 at which the results that get no warning
are at least 95% correct. A warning costs the user a look at the other likely materials,
while a confident wrong answer can send an item to the wrong bin, so the rule warns
generously. The threshold is saved in `classifier_meta.json`; the backend returns
`low_confidence` with every result and the assistant mentions it when explaining a result.

| Set | Photos warned | Accuracy when warned | Accuracy when not warned | Errors that got a warning |
|---|---:|---:|---:|---:|
| Validation | 94 of 378 (25%) | 63.8% | 95.1% | 34 of 48 |
| Test | 75 of 379 (20%) | 53.3% | 95.1% | 35 of 50 |

The earlier fixed cut-off of 0.50 would have warned on 11 test photos and missed 43 of the
50 errors. Expected calibration error over 10 bins is 0.063 on validation and 0.057 on
test: most photos score above 0.9 and are right about 95% of the time, but on both sets results
scored between 0.6 and 0.9 are right less often than their scores suggest. The scores have not
been recalibrated, so treat 0.75 as "unsure", not as "right three times in four".

### Near-duplicates across the split

[`classifier/near_duplicates.py`](classifier/near_duplicates.py) finds, for every test photo,
the most similar training photo using the saved model's pooled features.
[The 20 closest pairs](results/near_duplicates_top20.png) were checked by eye: in 19 of them
the test and training photos appear to show the same physical item, often shots taken moments apart
(the 20th shows two different flyers). The 26 test photos with a training photo at
similarity 0.85 or more were all classified correctly; the other 353 were 85.8% correct.
So the 86.8% test accuracy is probably about one point optimistic. A split that kept all
photos of one item together would need item labels that TrashNet does not have.

[Per-photo predictions](results/classifier_predictions.csv) · [Detailed metrics](results/classifier_test.json) ·
[Evaluation summary](results/classifier_evaluation.json)

## Reuse, verification and limits

- Keep [the model](models/waste_classifier.keras) with [its metadata](models/classifier_meta.json).
  The SHA-256 in the metadata binds it to this run. During the [reload check](results/reload_verification.json)
  all six probabilities for each of 12 training photos matched their in-memory references to
  within 0.00005 after API rounding. These probes check serialization. The test set measures generalization.
  See [how to reproduce the run](classifier/README.md).
- On 2026-12-15 the data preparation and the evaluation were rerun from a fresh download on
  a second machine (Linux, Python 3.13, CPU). The split manifests came out identical, and
  the test result was again 329 of 379 with the same confusion matrix; one probability
  differed in the fourth decimal place.
- A high softmax score can accompany a wrong prediction. Clean, single-item photos on a
  plain background may be easier than cluttered kitchen scenes. The network must choose
  one of its six classes even for unfamiliar items: a plain grey image scores glass 63%.
- Use this system for coursework and demonstrations. The project uses historical
  Toronto records. Check the current official guidance before making a disposal decision.
  Avoid using these predictions for automated sorting or enforcement.
- The server processes uploaded images in memory. The session retains the last result.
  Photos never leave the server. With `LLM_PROVIDER=gemini`, the user's chat questions and,
  for an explanation, the classifier's label and scores are sent to Google's Gemini API;
  the page says so under the chat box. Generated text can be wrong.
