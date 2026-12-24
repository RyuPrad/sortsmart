# Sources and licenses

The [MIT license](LICENSE) covers the SortSmart code and original project documentation. Third-party material retains its own terms.

## Course examples

The team adapted examples from the Fall 2026 COMP258 neural networks course at Centennial College, included with permission.

| Origin | Adaptation |
| --- | --- |
| Week 12 React client | [Photo upload and chat interface](frontend/src/App.jsx), session IDs, confidence display and source inspection. |
| Week 12 retrieval and indexing | [Source chunking and search](assistant/rag.py) and [provider-specific indexes](assistant/build_index.py). |
| Week 12 router and agent | [Three-route classifier](assistant/router.py), cross-validation, [photo context, follow-ups and fallback handling](assistant/agent.py). |
| Week 13 model client | [Language model and embedding providers](assistant/llm.py), offline simulation and retry behaviour. |

## TrashNet

Gary Thung and Mindy Yang created [TrashNet](https://github.com/garythung/trashnet/tree/6fa2b878c6c1b4304b91109070ce0edf9279bb31). The [original MIT notice](licenses/TrashNet-MIT.txt) applies to the example photos, their appearances in the screenshots and the images in the near-duplicate comparison. The full dataset is a separate download.

## MobileNetV2

The team used [Keras MobileNetV2](https://keras.io/api/applications/mobilenet/) with ImageNet initialization, added a six-class head and fine-tuned part of the backbone. See the [model card](MODEL_CARD.md) and [training code](classifier/train.py) for the changes. The upstream [Keras implementation](https://github.com/keras-team/keras/blob/master/keras/src/applications/mobilenet_v2.py) and [TensorFlow MobileNetV2 project](https://github.com/tensorflow/models/tree/master/research/slim/nets/mobilenet) carry [Apache 2.0](licenses/Apache-2.0.txt) notices. This repository contains the fine-tuned model and no ImageNet photos.

## Toronto Waste Wizard

Contains information licensed under the [Open Government Licence – Toronto](https://open.toronto.ca/open-data-licence/).

The [City of Toronto Waste Wizard lookup table](https://open.toronto.ca/dataset/waste-wizard-lookup-table/) supplied 47 records from a 2023 snapshot. The team selected records and normalized whitespace. This material also appears in search indexes and evaluation results. SortSmart is an independent educational project. Consult the [City’s current guidance](https://www.toronto.ca/wastewizard) before acting.
