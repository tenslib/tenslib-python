"""Facts from a text, as JSON that always has the same form.

    pip install tenslib
    python json_answer.py

The model downloads the first time, which is 2.5 GB.
"""

import json

import tenslib

model = tenslib.Model.pull("goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S", thinking=False)

LETTER = """Dear Mole, do come to lunch on Saturday! Badger is bringing a plum cake, Otter is bringing two jars of
honey, and I shall make the sandwiches. We start at noon, by the willow. Yours, Ratty"""

SCHEMA = {
    "type": "object",
    "properties": {
        "day": {"type": "string"},
        "place": {"type": "string"},
        "food": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"who": {"type": "string"}, "brings": {"type": "string"}},
                "required": ["who", "brings"],
            },
        },
    },
    "required": ["day", "place", "food"],
}

# The schema goes in twice: in the question, so that the model knows what's wanted, and as json_schema, so that it can't
# write anything else.
question = f"{LETTER}\n\nWhat does this letter say? Answer as JSON, on one line, that fits this schema:\n{json.dumps(SCHEMA)}"
reply = model.chat(question, json_schema=SCHEMA, temperature=0, max_tokens=400)

lunch = json.loads(reply.content)
print(f"Lunch: {lunch['day']}, {lunch['place']}")
for guest in lunch["food"]:
    print(f"- {guest['who']}: {guest['brings']}")
