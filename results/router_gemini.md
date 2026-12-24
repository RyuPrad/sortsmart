# Router report (gemini)

Embedding model `gemini:gemini-embedding-001:768`; examples 120 (sorting_rules 40, my_result 40, out_of_scope 40); held-out test 45 (sorting_rules 15, my_result 15, out_of_scope 15). Seed 42.

## 1. Hidden-layer size (5-fold cross-validation on router_examples.csv)

| hidden units | parameters | validation accuracy | validation log loss |
|---:|---:|---:|---:|
| 32 | 24,707 | 98.3% | 0.043 |
| 64 | 49,411 | 97.5% | 0.038 |
| 128 | 98,819 | 97.5% | 0.034 |

Chosen: 32 hidden units (highest validation accuracy; ties broken by log loss, then size).

## 2. Confidence threshold (out-of-fold validation predictions, 120 messages)

| threshold | correct | accuracy | sent to fallback | in-scope refused | out-of-scope answered |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 118 | 98.3% | 0 | 0 | 0 |
| 0.35 | 118 | 98.3% | 0 | 0 | 0 |
| 0.40 | 118 | 98.3% | 0 | 0 | 0 |
| 0.45 | 118 | 98.3% | 0 | 0 | 0 |
| 0.50 | 118 | 98.3% | 0 | 0 | 0 |
| 0.55 | 118 | 98.3% | 1 | 1 | 0 |
| 0.60 | 118 | 98.3% | 3 | 2 | 0 |
| 0.65 **chosen** | 118 | 98.3% | 3 | 2 | 0 |
| 0.70 | 117 | 97.5% | 4 | 3 | 0 |
| 0.75 | 117 | 97.5% | 5 | 3 | 0 |
| 0.80 | 116 | 96.7% | 6 | 4 | 0 |
| 0.85 | 116 | 96.7% | 6 | 4 | 0 |
| 0.90 | 113 | 94.2% | 10 | 7 | 0 |
| 0.95 | 111 | 92.5% | 14 | 9 | 0 |

Chosen threshold 0.65: the highest validation accuracy after the fallback; on a tie the highest threshold, because a refusal costs less than a wrong path.

## 3. Final model

Training 96, validation 24 (stratified, seed 42); Adam 1e-3, sparse categorical cross-entropy, batch 16, at most 200 epochs, early stopping on validation loss (patience 8, best weights restored): 96 epochs run, best epoch 88. Validation accuracy 95.8%.

Parameters by hand: (768 x 32 + 32) + (32 x 3 + 3) = 24,608 + 99 = 24,707; Keras count_params(): 24,707.

## 4. Held-out test set (45 messages, not used for any choice)

| Model | Test accuracy |
|---|---:|
| Keras MLP (argmax) | 100.0% (45/45) |
| Nearest-example baseline (cosine, same 96 training messages) | 100.0% (45/45) |
| Keras MLP + threshold 0.65 (what the app does) | 100.0% (45/45) |

Keras MLP:

| true \ predicted | sorting_rules | my_result | out_of_scope |
|---|---:|---:|---:|
| sorting_rules | 15 | 0 | 0 |
| my_result | 0 | 15 | 0 |
| out_of_scope | 0 | 0 | 15 |

Nearest-example baseline:

| true \ predicted | sorting_rules | my_result | out_of_scope |
|---|---:|---:|---:|
| sorting_rules | 15 | 0 | 0 |
| my_result | 0 | 15 | 0 |
| out_of_scope | 0 | 0 | 15 |

Keras MLP + threshold 0.65:

| true \ predicted | sorting_rules | my_result | out_of_scope |
|---|---:|---:|---:|
| sorting_rules | 15 | 0 | 0 |
| my_result | 0 | 15 | 0 |
| out_of_scope | 0 | 0 | 15 |

Messages the app routes differently from the label (MLP + threshold):

- none

## 5. Saved and reloaded

`models/assistant/gemini/router.keras` and `router_meta.json`; the reloaded model gives the same test probabilities: True.
