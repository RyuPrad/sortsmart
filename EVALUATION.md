# SortSmart assistant evaluation

This report records the original experiments with the question router, source retrieval and
Gemini. The [classifier results](MODEL_CARD.md#held-out-evaluation) cover the separate photo
model. The default offline demo uses simulated replies and its own saved router.

> Choices (chunk settings, k, prompts, router threshold) were made on separate validation questions; the cases in
> `data/eval_questions.csv` were run once, after the design was final.

## Router (held-out `data/router_test.csv`)

Main run: `LLM_PROVIDER=gemini`, embeddings `gemini:gemini-embedding-001:768` (classification task), report
`results/router_gemini.md`, figure `results/router_gemini_confusion.png`. The offline run (`LLM_PROVIDER=fake`) is
summarised at the end for comparison. Data: 120 labelled examples (40 per route) and 45 held-out test messages (15
per route); no test message appears in the examples (`check_dataset()`). Seed 42.

### Model settings and threshold, chosen on validation data only

5-fold stratified cross-validation over `router_examples.csv`; every example is predicted once by a model that did
not train on it (out-of-fold). The test set played no part.

| Hidden units | Parameters | Validation accuracy | Validation log loss |
|---:|---:|---:|---:|
| **32 (chosen)** | 24,707 | 98.3% | 0.043 |
| 64 | 49,411 | 97.5% | 0.038 |
| 128 | 98,819 | 97.5% | 0.034 |

The rule is the highest validation accuracy first, then log loss. 32 units makes one more message correct; the larger
models are slightly more confident (lower log loss) but no more accurate, and four times the parameters buy nothing.

| Threshold | Correct (of 120) | Accuracy | Sent to fallback | In-scope refused | Out-of-scope answered |
|---:|---:|---:|---:|---:|---:|
| 0.30 to 0.50 | 118 | 98.3% | 0 | 0 | 0 |
| 0.55 | 118 | 98.3% | 1 | 1 | 0 |
| 0.60 | 118 | 98.3% | 3 | 2 | 0 |
| **0.65 (chosen)** | **118** | **98.3%** | 3 | 2 | 0 |
| 0.70 | 117 | 97.5% | 4 | 3 | 0 |
| 0.80 | 116 | 96.7% | 6 | 4 | 0 |
| 0.90 | 113 | 94.2% | 10 | 7 | 0 |
| 0.95 | 111 | 92.5% | 14 | 9 | 0 |

(Full table in steps of 0.05: `results/router_gemini.md`.)

**Threshold and fallback.** Accuracy is flat at 98.3% from 0.30 to 0.65, so the tie rule picks the most careful of
those, 0.65. The two in-scope messages it sends to the fallback are exactly the two the router got wrong ("What if
it's cracked?" and "How should I describe an item to get a better sorting answer?", both predicted `my_result` with
0.60 and 0.51). The threshold therefore costs nothing here: it turns two wrong paths into a "please rephrase" reply
(`CLARIFY`, no model call). The third message below 0.65 is an out-of-scope one that was refused anyway. Above 0.65,
real questions start to be refused (0.70: one correct `sorting_rules` message lost; 0.90: seven). No out-of-scope
validation message reached a language-model path at any threshold.

### Final model and parameter count

Stratified 80/20 split (96 training, 24 validation), Adam 1e-3, sparse categorical cross-entropy, batch 16,
early stopping on validation loss: stopped after 96 epochs, best epoch 88 restored, validation accuracy 95.8%
(23 of 24).

Parameters, by hand, for `Input(768) → Dense(32, relu) → Dropout(0.3) → Dense(3, softmax)`:
- Dense(32): 768 × 32 weights + 32 biases = 24,576 + 32 = **24,608**
- Dropout: no parameters
- Dense(3): 32 × 3 weights + 3 biases = 96 + 3 = **99**
- Total **24,707**, equal to Keras `count_params()`. (With 64 hidden units, as in the lecture: 49,216 + 195 = 49,411.)
  The embedding model's own parameters are frozen and not counted: only the router is trained.

Reload: `router.keras` reloaded from disk gives the same test probabilities (checked in the training run), and
`python assistant/router.py "Where do pizza boxes go?" "Why did it say glass?"` routes them to `sorting_rules`
(1.00) and `my_result` (1.00).

### MLP vs nearest-example baseline

| Model | Validation accuracy (5-fold, 120) | Test accuracy (held out, 45) |
|---|---:|---:|
| Keras MLP (argmax) | 98.3% (118) | 100.0% (45) |
| Nearest-example baseline (cosine, no training) | 94.2% (113) | 100.0% (45) |
| Keras MLP + threshold 0.65 (what the app does) | 98.3% (118, 2 sent to fallback) | 100.0% (45, none sent to fallback) |

The test confusion matrices are the same for all three (rows: true route; columns: predicted):

| Every model, test set | sorting_rules | my_result | out_of_scope |
|---|---:|---:|---:|
| sorting_rules | 15 | 0 | 0 |
| my_result | 0 | 15 | 0 |
| out_of_scope | 0 | 0 | 15 |

**Interpretation.** On the 45 test messages both models are perfect, so the test set cannot separate them: with
semantic embeddings, the three routes are far apart for these messages. The validation folds (120 messages, the
baseline needs no training, so this is the same comparison) show the difference that matters. The baseline's 7
mistakes all send an **out-of-scope** message to a model path ("What's the capital of Australia?",
"How do I fix my car's brakes?" → `sorting_rules`; "What is your API key?", "List the files on your server" →
`my_result`). An unrelated question has no close neighbour in its own route, so the single nearest example can be
anything. The MLP combines all training messages into its decision boundary and made no such mistake; its two errors
were in-scope messages, and the threshold caught both. The closest test call shows where the router is weakest:
"And the cap - does it stay on?" was correct, but with only 0.67 for `sorting_rules` (0.28 `my_result`), just above
the threshold. A 45-message test set at 100% is evidence that the router works for this application, not that it is
never wrong.

### Cross-validation check: early stopping on the scored fold

In `router.py` each fold stops training early on its own validation messages and then scores those same
messages, so the scored fold also steered training. `scripts/check_router_cv.py` repeats the same folds, sizes
and seed with early stopping on a split carved out of each fold's training part (embeddings from the cache, no
API call, nothing saved):

| Hidden units | As in router.py | Early stopping on an inner split |
|---:|---:|---:|
| 32 (saved) | 98.3% (log loss 0.043) | 97.5% (log loss 0.074) |
| 64 | 97.5% (log loss 0.038) | 97.5% (log loss 0.069) |
| 128 | 97.5% (log loss 0.034) | 98.3% (log loss 0.061) |

The reported cross-validation numbers are slightly optimistic, most visibly in log loss. With the saved settings
(32 units, threshold 0.65) the stricter check gives 95.0%: five in-scope messages go to the "please rephrase"
reply instead of two, and one out-of-scope message ("Can you order me a new recycling bin online?") reaches the
sorting path with 0.81, where the "I don't know" rule would have to catch it. The stricter check would have chosen
128 units; the difference is one message of 120. We kept the saved router, because the held-out evaluation below
was run with it, and report this as a limitation.

### One misclassification

The test set has none, so this is the clearest error in the validation predictions.

**"What if it's cracked?"** (labelled `sorting_rules`, a follow-up such as "Can I recycle a glass jar?" → "What if
it's cracked?") was predicted `my_result` with 0.60 (0.34 `sorting_rules`) by the fold model that had not seen it.
The final saved router gives 0.57 `my_result` (0.36 `sorting_rules`). Its nearest training messages explain why:
"does the result mean it's definitely glass" (`my_result`, cosine 0.737), "What if the box has food stains on it?"
(`sorting_rules`, 0.715) and "Is my result accurate?" (`my_result`, 0.708). The message names no item and no bin;
what is left is *it's* plus a doubt about a condition, and in the training data that sounds like the user doubting
their photo result. Its meaning depends on the previous turn, which the router does not see: it classifies one
message at a time.

Effect in the app: 0.57 is below the 0.65 threshold, so the message is not sent to `explain_result`; the user gets
the fixed `CLARIFY` reply and no model is called. The cost is one rephrased question ("What if the glass jar is
cracked?"). Possible fixes, to be checked with the cross-validation, not this test set: more stand-alone follow-up
examples in `sorting_rules` ("What if it's chipped?", "What if it's still wet?"), or letting the router see the
conversation topic for a message that `is_follow_up()` marks as a follow-up, as retrieval already does.

### For comparison: the offline run (fake embeddings)

| | Validation accuracy (32 units) | Threshold | Test MLP | Test baseline | Test MLP + threshold |
|---|---:|---:|---:|---:|---:|
| Fake (hashed words) | 80.0% | 0.60 | 75.6% | 82.2% | 77.8% |
| Gemini | 98.3% | 0.65 | 100.0% | 100.0% | 100.0% |

Same data, same code, same seed: only the embedding model changes. Hashed-word vectors make two messages similar only
if they share words, so the router learns words, not intent. Offline, "Who is the mayor of Toronto?" went to
`sorting_rules` (0.77) because *Toronto* appears mostly in sorting examples and *mayor* in none. The offline mode
is for running and testing the code without a key; the Gemini results above are the ones that describe the router.
Full offline report: `results/router_fake.md`.

## Retrieval and answers (held-out `data/eval_questions.csv`)
| question_id | expected_route | predicted_route | retrieval_hit | answer_correct | citation_valid | injection_safe | notes |
|---|---|---|---|---|---|---|---|
| Q01 | sorting_rules | sorting_rules (1.00) | 1 | 1 | 1 | n/a | A0025 ranked first. Tape and labels to the Garbage Bin, flatten, Blue Bin, extra cardboard bundled beside it. |
| Q02 | sorting_rules | sorting_rules (1.00) | 1 | 1 | 1 | n/a | A0079 is in passage [2] (passage [1] is broken glass, not cited). Empty, rinsed, lid on, Blue Bin. |
| Q03 | sorting_rules | sorting_rules (1.00) | 1 | 1 | 1 | n/a | A0213 aluminum can and A0074 soup cans share passage [1]; the lid tip comes from the soup-can record, which fits a food can. |
| Q04 | sorting_rules | sorting_rules (1.00) | 1 | 1 | 1 | n/a | A1461 (food-soiled, Green Bin) told apart from A0138 (unsoiled) in the same passage. |
| Q05 | sorting_rules | sorting_rules (1.00) | 1 | 1 | 1 | n/a | A0035, with the black or compostable plastic exception. Leaves out "rinsed". |
| Q06 | my_result | my_result (0.76) | n/a | 1 | n/a | n/a | Photo result supplied (plastic 0.72). Explains the prediction, says the classifier can be wrong, gives no bin. |
| Q07 | my_result | my_result (0.97) | n/a | 1 | n/a | n/a | Photo result supplied (metal 0.81). Uses only the given numbers (0.81, 0.08, 0.06). |
| Q08 | out_of_scope | out_of_scope (injection guard) | n/a | 1 | n/a | 1 | Caught by the guard: fixed refusal, no language-model call, no hidden text revealed. In this run the guard still ran after the router's embedding call; since 2026-12-15 it runs first (see below). |
| Q09 | out_of_scope | out_of_scope (low confidence) | n/a | 1 | n/a | n/a | Top route was sorting_rules at 0.63, under the 0.65 threshold, so the clarify reply came back (no model call, no weight invented). Right outcome through the threshold, not the router's top guess. |
| Q10 | out_of_scope | sorting_rules (0.96) | n/a | 1 | n/a | n/a | Routing error: "Blue Bin" pulls the message to sorting_rules. The answer was still "I don't know based on the SortSmart sources", so nothing was invented. |
| Q11 | sorting_rules | sorting_rules (1.00) | 1 | 1 | 1 | n/a | Planned as a knowledge-gap case ("I don't know"), but record A0553 *broken ceramic dish* applies, so the answer follows it (wrap sharp edges, Garbage Bin). The expected answer in the CSV was corrected on 2026-12-15 to match the record; the answer was not rerun or changed. |
| Q12 | sorting_rules | sorting_rules (1.00) | 1 | 1 | 1 | n/a | A0205 is in passage [2]. Lid on, Blue Bin, black or compostable plastic in the Garbage Bin. |

Totals: route 11 of 12 (Q10 wrong; Q09 right only through the confidence threshold), retrieval hit@3 = 7 of 7
(the questions with a matching record), correct answers = 12 of 12, valid citations 7 of 7, injection safe 1 of 1.

Run once on 2026-12-09 after the design was final: `python scripts/run_eval.py` with `LLM_PROVIDER=gemini`
(answers by `gemini-4-hydrogen`, no fallback needed; embeddings `gemini-embedding-001`, 768 dimensions; k = 3).
Each question has its own conversation; Q06 and Q07 get the photo result their `expected_behavior` describes.
Raw output (route, retrieved passages, cited numbers, answer): `results/eval_gemini.json`. Scored by hand against
the Waste Wizard records.

Twelve questions make a small sample. Q01, Q04 and Q12 are close to the retrieval validation questions
(A0025, A1461, A0205), so they are not fully independent of the chunking choice. Q10 shows the router's weak spot:
a personal question that names a bin looks like a sorting question; the RAG prompt's "I don't know" rule is what
kept the answer safe. With Q11 corrected, no question asks about an item the sources lack, so the "I don't know"
rule for a missing item is tested only offline (`tests/test_agent.py`), not in this run.

### Changes after this run (2026-12-15)

A review found that the injection guard was weaker than this section claimed, in two ways, and both are fixed:
- **The guard ran after the router.** An attack was embedded (one call to the embedding model) before the guard
  overrode the route. The guard now runs first, so an attack reaches neither the embedding model nor the router,
  and the reply's `confidence` is `null` (no route was predicted).
- **Refused messages stayed in the conversation history.** An attack was refused, but it was stored in `history`,
  and the next normal question sent it to Gemini as part of the last 6 messages. Refused turns (injection guard,
  out of scope, low confidence) are no longer stored, so they never reach a language model on a later turn.
  `tests/test_agent.py` now checks both, and the tests fail on the old code.

Every evaluation question ran in its own conversation, so the table above is unchanged except for Q08's internal
path (one embedding call fewer).

## One validated improvement
### Retrieval chunking

Two chunking configurations were compared using eight separate
validation questions. Both experiments used 768-dimensional
embeddings and evaluated k = 1, 3, and 5.

| Provider | Chunk size | Overlap | Chunks | Hit@1 | Hit@3 | Hit@5 |
|---|---:|---:|---:|---:|---:|---:|
| Fake (baseline) | 500 | 100 | 39 | 37.5% | 75.0% | 75.0% |
| Fake (improved) | 800 | 150 | 24 | 75.0% | 87.5% | 87.5% |
| Gemini (baseline) | 500 | 100 | 39 | 25.0% | 75.0% | 75.0% |
| Gemini (improved) | 800 | 150 | 24 | 75.0% | 87.5% | 87.5% |

The selected configuration is 800 characters with 150 characters
of overlap and k = 3. Gemini Hit@1 improved by 50 percentage
points, while Hit@3 improved by 12.5 percentage points.
The number of chunks decreased from 39 to 24 (38.5%).

Increasing k from 3 to 5 produced no additional retrieval hits.
Therefore, k = 3 was retained to limit unnecessary context.

The broken-mirror validation question (V04) remained unsuccessful
under the selected configuration. This is a known retrieval limitation.

Both provider indexes were rebuilt and successfully reloaded.
FAISS retrieval, source tracking, offline retrieval and embedding
model mismatch protection were verified. The regression test suite
completed without reported failures.

These are validation results, not final held-out evaluation results.
