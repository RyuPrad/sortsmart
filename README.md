# SortSmart

Photograph one household item to see which of six materials it most resembles. Then ask about a specific item, such as an empty plastic bottle, and inspect the Toronto Waste Wizard records behind the answer.

**86.8% accuracy on 379 test photos** · [Try the demo](#try-the-demo) · [Model card](MODEL_CARD.md) · [Architecture](docs/architecture.md) · [Team](#team)

SortSmart began as a five-person neural networks project. **Ryu Pradana** trained the [MobileNetV2 classifier](classifier/train.py) and built the [FastAPI backend](backend/main.py) that links predictions to follow-up questions.

![SortSmart classifying a plastic bottle and retrieving a Toronto source for a follow-up question](docs/images/classification.png)

## Try the demo

The repository includes the trained classifier, two example photos, a question router and a search index. After installation, the default demo runs locally without an API key. **Photo predictions and source retrieval are real. Offline chat replies are simulated.**

Use Python 3.13 and Node.js 24 for the tested setup. From a terminal with a Python virtual environment active, run

```sh
git clone https://github.com/RyuPrad/sortsmart.git
cd sortsmart
python -m pip install -r requirements.txt
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
```

Wait for the server to finish loading the models. Open a second terminal in the cloned repository and run

```sh
cd frontend
npm ci
npm run dev
```

Open [localhost:5173](http://localhost:5173). The first load can take a moment on a CPU.

1. Select [the plastic bottle](examples/plastic32.jpg) from the `examples` folder and click **Classify photo**.
2. Ask **Why did it say plastic?** to see the assistant use the last prediction in this session.
3. Ask **Where do plastic bottles go?** and expand **Sources** to find the water bottle entry, A0205.
4. Select **Start over**, then classify [the glass jar](examples/glass463.jpg) to see a low-confidence mistake.

For live answers, see [Gemini and Ollama setup](docs/architecture.md#live-chat). Gemini requests may incur charges. SortSmart uses a **2023** snapshot of 47 Toronto records. Check the [current Waste Wizard](https://www.toronto.ca/wastewizard) before deciding how to dispose of an item.

## How it works

| Component | What it does |
| --- | --- |
| [React and Vite](frontend/src) | Preview an upload, compare class scores, follow a conversation and inspect numbered sources. |
| [FastAPI](backend) | Validate files, load both models once and associate each tab’s questions with its last result. |
| [TensorFlow and Keras](classifier) | Fine-tune MobileNetV2 on TrashNet to distinguish cardboard, glass, metal, paper, plastic and trash. |
| [LangGraph and FAISS](assistant) | Route questions to a photo explanation, a search over approved sources or a fixed fallback. |

The classifier runs locally on the server. Live chat can see the predicted material and scores, but the app never sends the uploaded photo to a language model. See the [API examples and data flow](docs/architecture.md#api).

## How well does the classifier work?

We removed six conflicting duplicate images and split the remaining 2,521 by material. We used 1,764 photos for training, 378 for validation and 379 for testing.

| Model | Test accuracy | Macro F1 |
| --- | ---: | ---: |
| Always predict paper | 23.5% | 0.063 |
| Colour histogram and logistic regression | 64.6% | 0.633 |
| **Fine-tuned MobileNetV2** | **86.8% (329/379)** | **0.8465** |

A glass jar illustrates why the app shows all six scores. The model ranked plastic first at 43.2%, ahead of metal and glass. The app flagged the prediction because the top score fell below 88%, a threshold chosen on validation photos. It flagged 35 of the 50 errors in the test set.

<details>
<summary>See the glass jar and the competing predictions</summary>

![A glass jar incorrectly classified as plastic at 43.2%, with a low-confidence warning](docs/images/uncertain.png)

</details>

The two demo photos come from the validation set. Many TrashNet images have plain backgrounds, and some show the same object from different angles across splits. The [near-duplicate audit](MODEL_CARD.md#near-duplicates-across-the-split) explains why performance on new household photos may be lower.

[Training and reproduction](classifier/README.md) · [Confusion matrix](results/classifier_confusion.png) · [Test predictions](results/classifier_predictions.csv) · [Assistant evaluation](EVALUATION.md)

## Verification

Run `python -m pytest` from the root. The offline suite exercises the saved networks, checks the split manifests, recomputes the reported metrics and tests session isolation, invalid uploads and chat fallbacks. [The demo test](tests/test_demo.py) covers both example photos. Run `npm run build` in `frontend` to check the production bundle.

## Team

| Contributor | Work |
| --- | --- |
| Ryu Pradana | Audited the dataset, trained and evaluated MobileNetV2, verified saved predictions, built the FastAPI endpoints and session handling, integrated the assistant and ran the end-to-end evaluation. |
| Kazi Islam | Built the React interface, including drag-and-drop uploads, probability bars, chat, source citations and error recovery. |
| Basem Al Balkhi | Prepared the Toronto documents, tuned retrieval, compared embeddings and validated the FAISS index. |
| Hung Sheung (Katrina) Wong | Built the question router and LangGraph agent, trained and compared routing models, and implemented follow-ups and fallback behaviour. |
| Shakuntala Rayamajhi | Designed the evaluation questions and expected results for routing, source grounding, missing information and prompt injection. |

The team adapted the COMP258 Week 12 React and assistant examples and the Week 13 language model client. [Code origins and third-party notices](THIRD_PARTY.md) describe what changed.

## License

[MIT](LICENSE) covers the project code. The [data and model notices](THIRD_PARTY.md) apply separately. Contains information licensed under the [Open Government Licence – Toronto](https://open.toronto.ca/open-data-licence/).
