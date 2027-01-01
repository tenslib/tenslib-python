"""A model that calls your own functions, with every step in view.

    pip install tenslib
    python tools.py

The model downloads the first time, which is 2.5 GB. If you'd rather hand over the functions and have all this done for you, that's
what tensrun's tools=[...] does: https://github.com/tenslib/tensrun-python
"""

import json

import tenslib

model = tenslib.Model.pull("goldnode/Nemotron-3.5-Bolt-E2B-gnde-GGUF:Q4_K_S", thinking=False)

BOATS = {"Saturday": 3, "Sunday": 0}


def boats_free(day):
    return {"day": day, "boats": BOATS.get(day, 0)}


TOOLS = [{
    "type": "function",
    "function": {
        "name": "boats_free",
        "description": "How many rowing boats are free to hire on a day.",
        "parameters": {
            "type": "object",
            "properties": {"day": {"type": "string", "enum": ["Saturday", "Sunday"]}},
            "required": ["day"],
        },
    },
}]

messages = [{"role": "user", "content": "Could I hire a rowing boat on Saturday?"}]

for _ in range(5):      # a limit, in case it never stops asking
    reply = model.chat(messages, tools=TOOLS, temperature=0, max_tokens=300)
    if not reply.tool_calls:
        print(reply.content)
        break
    messages.append({"role": "assistant", "content": reply.content, "tool_calls": reply.tool_calls})
    for call in reply.tool_calls:
        arguments = json.loads(call["function"]["arguments"])
        result = boats_free(**arguments)
        print(f"(it called {call['function']['name']} with {arguments}, and got {result})")
        messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})
