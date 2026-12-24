# SortSmart photo classifier

The app loads `models/waste_classifier.keras` and `models/classifier_meta.json` once at startup.
Use `CLASSIFIER_DIR=models` for a demonstration. The backend accepts JPEG, PNG and WebP, applies
the orientation tag, converts to RGB and resizes to 224 × 224 using bilinear interpolation.
The saved network scales the pixels from 0–255 to −1 to 1 and returns six probabilities in order
for cardboard, glass, metal, paper, plastic and trash. See the [model card](../MODEL_CARD.md).

## Reproduce the experiment

Run from the repository root in a separate working copy, with the dependencies in
`requirements.txt`. Training replaces the local classifier and its metadata. To use the
app with the saved classifier, skip all four commands.

```bash
python -I data/download_trashnet.py
python -I classifier/prepare.py
python -I classifier/train.py
python -I classifier/evaluate.py
python -I classifier/near_duplicates.py      # optional audit, after evaluate.py
```

1. The downloader verifies the pinned archive's SHA-256. Raw photos stay local.
2. Preparation groups files by the SHA-256 of their decoded, upright RGB pixels. A photo
   with conflicting labels is removed from every class. The four CSV files in `data/splits`
   record the retained and excluded paths. Seed 42 fixes the stratified 70/15/15 split.
3. Training uses only the training and validation lists. Keras downloads ImageNet weights
   on the first run. The frozen network extracts features from each training photo and
   three augmented versions. The output layer learns from these features. Fine-tuning
   starts from the best head and uses fresh training augmentation. Batch normalization
   remains frozen. Higher validation macro F1 wins, with lower validation loss breaking ties.
   The chosen model and twelve reference predictions are saved together. The history is in
   `results/classifier_training.json`, with the epoch's mean training loss (`train_loss`) and the
   validation loss, accuracy and macro F1. Runtime and floating-point results can vary by machine.
4. Evaluation reloads the selected file through the same code as the API and checks the
   reference probabilities. It then scores the validation photos and chooses the "unsure"
   threshold on them (the rule is in `evaluate.py` and the model card), saving it in
   `classifier_meta.json`, before it scores the training and test photos. It also scores two
   baselines on the same splits (`baseline.py`: the most common class, and a colour histogram
   with logistic regression). Results: per-photo CSVs for validation and test,
   `classifier_test.json`, `classifier_evaluation.json` and `.md` (baselines, train / validation /
   test scores, unsure warning, calibration), the confusion matrix and the learning curves.
   Test labels play no role in selecting weights or the threshold. It takes several minutes on a CPU.
5. `near_duplicates.py` finds the most similar training photo for every test photo and draws
   the 20 closest pairs, to check whether the same item appears on both sides of the split.

## Check the saved file without retraining

With the original photos available and `CLASSIFIER_DIR=models`, run
`python -I scripts/verify_reload.py` to compare two training photos per class against
their saved references. The API rounds scores to four decimal places. The evaluation
requires a maximum absolute difference of 0.0001 or less. Use the offline tests in
`tests/test_photo_pipeline.py` to check the manifests and recompute accuracy and
macro F1 from the stored predictions without downloading images.
