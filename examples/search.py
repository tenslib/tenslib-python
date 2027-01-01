"""Search by meaning, not by words.

    pip install tenslib numpy
    python search.py

The model is small, and made for this: about 130 MB.
"""

import numpy as np

import tenslib

model = tenslib.Model.pull("BAAI/bge-small-en-v1.5")

NOTES = [
    "The spare key is under the blue flowerpot.",
    "Badger's birthday is on the ninth of May.",
    "The boat needs a coat of varnish before the summer.",
    "Mole takes two sugars in his tea.",
    "The best blackberries grow along the lane to the mill.",
    "Turn the water off at the tap behind the cooker.",
]

vectors = model.embed(NOTES, numpy=True)        # a row for each note, each of length 1

# This model finds more when a question begins with these words. Others have words of their own, or none: their pages say.
BEFORE = "Represent this sentence for searching relevant passages: "

for question in ["How do I get in if I'm locked out?", "Where can I pick fruit?", "How does Mole like a hot drink?"]:
    likeness = vectors @ model.embed([BEFORE + question], numpy=True)[0]
    best = int(np.argmax(likeness))
    print(f"{question}\n    {NOTES[best]}  ({likeness[best]:.2f})")
