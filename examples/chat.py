"""A conversation, with each answer printed as it's written.

    pip install tenslib
    python chat.py

The model downloads the first time, which is 2.5 GB. It runs on an ordinary computer, and faster with a graphics card.
"""

import tenslib

model = tenslib.Model.pull("goldnode/gemma-4-E2B-it-gnde-GGUF:Q4_K_S", thinking=False)

# A model has no memory of its own: each time, it's given the whole conversation.
messages = [{"role": "system", "content": "You are Ratty, who loves the river. Answer in two sentences."}]

for question in ["What shall we do today?", "What should we bring to eat?", "And if it rains?"]:
    print(f"\n> {question}")
    messages.append({"role": "user", "content": question})
    with model.chat(messages, stream=True, max_tokens=200) as stream:
        for piece in stream:
            print(piece.text, end="", flush=True)
    print()
    messages.append({"role": "assistant", "content": stream.reply.content})

print(f"\nThe last answer was written at {stream.reply.timings['predicted_per_second']:.0f} tokens a second.")
