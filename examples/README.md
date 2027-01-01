# Examples

Each of these is a whole program, short enough to read in a minute. They run as they are, and download the model they need the first time.

```bash
pip install tenslib numpy
python chat.py
```

| | What it does | Download |
|---|---|---|
| [chat.py](chat.py) | a conversation, with the answers printed as they're written | 2.5 GB |
| [json_answer.py](json_answer.py) | facts from a letter, as JSON in a form you choose | 2.5 GB |
| [tools.py](tools.py) | a model that calls your own function to find its answer | 2.5 GB |
| [search.py](search.py) | finds the note that answers a question, even in other words | 130 MB |

The first two use the same model, so that's one download.

For longer ones, with every step explained, see [tensrun's tutorials](https://github.com/tenslib/tensrun-python/blob/main/docs/README.md). tensrun is built on this package and
needs less code. [Going further with tenslib](https://github.com/tenslib/tensrun-python/blob/main/docs/going-further.md) is about using this one directly.
