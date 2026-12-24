# Assistant reference documents

- [Toronto Waste Wizard](toronto_waste_wizard.txt) contains 47 selected entries from the City’s 2023 snapshot. See [licensing and attribution](../../THIRD_PARTY.md#toronto-waste-wizard).
- [SortSmart user guide](sortsmart_guide.txt) describes the app and its limitations. The introductory line about educational use records the original course context. The team has also released this guide under the [project license](../../LICENSE). The text is preserved so the saved embeddings match the evaluated documents.

The [index builder](../../assistant/build_index.py) reads only the text files in this directory. It splits them into 24 overlapping passages using a target size of 800 characters and 150 characters of overlap. A passage can start or end partway through a record.

After changing a source, run `python assistant/build_index.py` from the repository root for each provider you use. Online embedding requests can incur charges.
