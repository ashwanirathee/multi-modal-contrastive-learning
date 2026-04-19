import numpy as np

VOCAB = [
    "[PAD]", "[UNK]",
    "this", "is", "a", "picture", "of", "the", "handwritten", "digit", "number",
    "looks", "like", "maybe", "it", "shows",
    "zero", "one", "two", "three", "four", "five",
    "six", "seven", "eight", "nine",
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9",
]

ID_TO_WORD = ["zero", "one", "two", "three", "four",
              "five", "six", "seven", "eight", "nine"]

token_to_id = {tok: i for i, tok in enumerate(VOCAB)}
PAD_ID = token_to_id["[PAD]"]
UNK_ID = token_to_id["[UNK]"]

def text_to_ids(text, max_len=12):
    tokens = text.lower().split()
    ids = []
    for tok in tokens:
        ids.append(token_to_id.get(tok, UNK_ID))
    if len(ids) < max_len:
        ids += [PAD_ID] * (max_len - len(ids))
    else:
        ids = ids[:max_len]
    return np.array(ids, dtype=np.int64)  # [max_len]

def random_caption_for_label(label: int) -> str:
    word = ID_TO_WORD[label]
    digit = str(label)

    templates = [
        "this is the digit {word}",
        "a picture of the handwritten digit {word}",
        "this image shows the number {digit}",
        "looks like the number {word}",
        "maybe it is digit {digit}",
        "handwritten {word} from mnist",
        "a small picture of number {word}",
    ]

    tmpl = np.random.choice(templates)
    return tmpl.format(word=word, digit=digit)
