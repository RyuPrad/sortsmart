# Classifier evaluation (written by classifier/evaluate.py)

| Model | Validation accuracy | Validation macro F1 | Test accuracy | Test macro F1 |
|---|---:|---:|---:|---:|
| Always "paper" (most common training class) | 23.5% | 0.064 | 23.5% | 0.063 |
| Colour histogram + logistic regression (C = 0.01, chosen on validation) | 62.4% | 0.608 | 64.6% | 0.633 |
| MobileNetV2, frozen backbone, head only (best head epoch) | 84.1% | 0.814 | not scored | not scored |
| **MobileNetV2, fine-tuned (saved model)** | 87.3% | 0.841 | **86.8%** | **0.847** |

| Saved model on | Photos | Accuracy | Macro F1 | Log loss |
|---|---:|---:|---:|---:|
| train | 1764 | 99.8% | 0.998 | 0.026 |
| validation | 378 | 87.3% | 0.841 | 0.422 |
| test | 379 | 86.8% | 0.847 | 0.453 |

Unsure warning: below **0.88** (lowest threshold from 0.50 to 0.99 (step 0.01) at which validation predictions with confidence at or above it are at least 95% correct).

| Set | Photos warned | Accuracy when warned | Accuracy when not warned | Errors that got a warning |
|---|---:|---:|---:|---:|
| validation | 94 of 378 (25%) | 63.8% | 95.1% | 34 of 48 |
| test | 75 of 379 (20%) | 53.3% | 95.1% | 35 of 50 |

Expected calibration error (10 bins): validation 0.063, test 0.057.

Recyclable materials vs trash on the test set: 96.8% on the right side; 38 of 50 errors stay among the five recyclable materials; 7 trash photos were called recyclable and 5 recyclable photos were called trash.
