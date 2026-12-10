"""DRAFT sketch (not run): turn rendered ECG images + labels into the HF dataset shape Halo's VLM SFT path reads.

Shape (the one tests/cpu/models/test_muse_glimmer_image_rows.py builds): a `messages` column whose user turn holds
{"type": "image"} placeholders, and an `images` column of datasets.Image, one entry per placeholder, in order.
Text-only general rows carry `images: []`. ECG and general rows live in ONE dataset with train and validation
splits, so no `dataset:` list drops the images column (halo/data/sources/corpus.py:200-222) and no test_size
re-split happens (dataset-formats.md:13-19).

Every image is rendered (or resized once, with the same filter the generator, eval and demo use) to an exact
multiple of 28 px, so the processor's smart_resize keeps it as is and the token count is known in advance:
1008x1344 -> 36x48 = 1,728 tokens; 1568x2016 -> 56x72 = 4,032 tokens (image_processing_muse_glimmer.py, smart_resize).
"""

import json
import random

from datasets import Dataset, DatasetDict, Features, Image, Sequence, Value

SYSTEM = (
    "You read photographs and scans of 12-lead ECG printouts. Give a preliminary read for research use; "
    "it needs clinical confirmation.\n\nReasoning strength: low."
)


def ecg_row(record: dict, question: str, answer: str, reasoning: str | None = None) -> dict:
    assistant = {"role": "assistant", "content": answer}
    if reasoning:
        assistant["reasoning_content"] = reasoning  # renders as the `to=self` segment and trains (muse-glimmer.md:33-34)
    return {
        "id": record["id"],
        "messages": json.dumps(
            [
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]},
                assistant,
            ]
        ),
        "images": [record["image_path"]],
    }


def build(ecg_train, ecg_val, general_train, seed: int = 1234) -> DatasetDict:
    rng = random.Random(seed)
    train = ecg_train + general_train
    rng.shuffle(train)  # mixing is fixed here, at build time, with a recorded seed
    features = Features({"id": Value("string"), "messages": Value("string"), "images": Sequence(Image())})
    # `messages` as JSON text: a conversation stored as a JSON string parses like a list (dataset-formats.md:178),
    # and it avoids Arrow struct drift between image rows, text rows and rows with/without reasoning_content.
    return DatasetDict(
        {
            "train": Dataset.from_list(train, features=features),
            "validation": Dataset.from_list(ecg_val, features=features),
        }
    )


# build(...).push_to_hub("inek3/ecg-sft-v1", private=True)  # image bytes embed in the parquet; record the commit
