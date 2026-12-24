# Router report (fake)

Embedding model `fake:hashed-words:768`; examples 120 (sorting_rules 40, my_result 40, out_of_scope 40); held-out test 45 (sorting_rules 15, my_result 15, out_of_scope 15). Seed 42.

## 1. Hidden-layer size (5-fold cross-validation on router_examples.csv)

| hidden units | parameters | validation accuracy | validation log loss |
|---:|---:|---:|---:|
| 32 | 24,707 | 80.0% | 0.546 |
| 64 | 49,411 | 78.3% | 0.563 |
| 128 | 98,819 | 78.3% | 0.554 |

Chosen: 32 hidden units (highest validation accuracy; ties broken by log loss, then size).

## 2. Confidence threshold (out-of-fold validation predictions, 120 messages)

| threshold | correct | accuracy | sent to fallback | in-scope refused | out-of-scope answered |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 96 | 80.0% | 0 | 10 | 12 |
| 0.35 | 96 | 80.0% | 0 | 10 | 12 |
| 0.40 | 97 | 80.8% | 1 | 10 | 11 |
| 0.45 | 98 | 81.7% | 7 | 10 | 10 |
| 0.50 | 97 | 80.8% | 17 | 12 | 9 |
| 0.55 | 98 | 81.7% | 19 | 12 | 8 |
| 0.60 **chosen** | 100 | 83.3% | 25 | 12 | 6 |
| 0.65 | 96 | 80.0% | 36 | 17 | 5 |
| 0.70 | 97 | 80.8% | 40 | 19 | 3 |
| 0.75 | 93 | 77.5% | 51 | 25 | 1 |
| 0.80 | 89 | 74.2% | 56 | 29 | 1 |
| 0.85 | 83 | 69.2% | 70 | 37 | 0 |
| 0.90 | 71 | 59.2% | 87 | 49 | 0 |
| 0.95 | 58 | 48.3% | 102 | 62 | 0 |

Chosen threshold 0.60: the highest validation accuracy after the fallback; on a tie the highest threshold, because a refusal costs less than a wrong path.

## 3. Final model

Training 96, validation 24 (stratified, seed 42); Adam 1e-3, sparse categorical cross-entropy, batch 16, at most 200 epochs, early stopping on validation loss (patience 8, best weights restored): 105 epochs run, best epoch 97. Validation accuracy 79.2%.

Parameters by hand: (768 x 32 + 32) + (32 x 3 + 3) = 24,608 + 99 = 24,707; Keras count_params(): 24,707.

## 4. Held-out test set (45 messages, not used for any choice)

| Model | Test accuracy |
|---|---:|
| Keras MLP (argmax) | 75.6% (34/45) |
| Nearest-example baseline (cosine, same 96 training messages) | 82.2% (37/45) |
| Keras MLP + threshold 0.60 (what the app does) | 77.8% (35/45) |

Keras MLP:

| true \ predicted | sorting_rules | my_result | out_of_scope |
|---|---:|---:|---:|
| sorting_rules | 13 | 1 | 1 |
| my_result | 3 | 11 | 1 |
| out_of_scope | 2 | 3 | 10 |

Nearest-example baseline:

| true \ predicted | sorting_rules | my_result | out_of_scope |
|---|---:|---:|---:|
| sorting_rules | 14 | 1 | 0 |
| my_result | 1 | 14 | 0 |
| out_of_scope | 3 | 3 | 9 |

Keras MLP + threshold 0.60:

| true \ predicted | sorting_rules | my_result | out_of_scope |
|---|---:|---:|---:|
| sorting_rules | 12 | 0 | 3 |
| my_result | 1 | 11 | 3 |
| out_of_scope | 2 | 1 | 12 |

Messages the app routes differently from the label (MLP + threshold):

- 'What do I do with old ceramic floor tiles?': routed out_of_scope, labelled sorting_rules (sorting_rules 0.31, my_result 0.07, out_of_scope 0.63)
- 'And the cap - does it stay on?': routed out_of_scope, labelled sorting_rules (sorting_rules 0.16, my_result 0.55, out_of_scope 0.29)
- 'What kinds of images work best with SortSmart?': routed out_of_scope, labelled sorting_rules (sorting_rules 0.56, my_result 0.12, out_of_scope 0.32)
- 'What were the runner-up materials for my upload?': routed out_of_scope, labelled my_result (sorting_rules 0.44, my_result 0.32, out_of_scope 0.24)
- 'Break down the prediction for me': routed out_of_scope, labelled my_result (sorting_rules 0.09, my_result 0.36, out_of_scope 0.55)
- 'How should I interpret the percentages it showed?': routed out_of_scope, labelled my_result (sorting_rules 0.53, my_result 0.17, out_of_scope 0.30)
- 'Did it recognize my object correctly?': routed sorting_rules, labelled my_result (sorting_rules 0.72, my_result 0.13, out_of_scope 0.15)
- 'Draft a birthday message for my mom': routed sorting_rules, labelled out_of_scope (sorting_rules 0.70, my_result 0.16, out_of_scope 0.14)
- 'Schedule a pickup for my old couch': routed my_result, labelled out_of_scope (sorting_rules 0.08, my_result 0.65, out_of_scope 0.27)
- 'Who is the mayor of Toronto?': routed sorting_rules, labelled out_of_scope (sorting_rules 0.77, my_result 0.06, out_of_scope 0.18)

## 5. Saved and reloaded

`models/assistant/fake/router.keras` and `router_meta.json`; the reloaded model gives the same test probabilities: True.
