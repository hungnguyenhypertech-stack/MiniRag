# Python primer for this tutorial

You don't need to learn all of Python to follow the tutorial. This page covers only the syntax that appears in the code, each with an example taken from the tutorial files. Read it once, then come back when something in the code looks strange.

## Running code and installing packages

```bash
python3 -m venv .venv          # create an isolated "virtual environment" folder
source .venv/bin/activate      # macOS/Linux: use it (Windows: .venv\Scripts\activate)
pip install -r requirements.txt  # install the libraries listed in the file
python 01_minimal_rag.py       # run a script
```

A virtual environment keeps this project's libraries separate from the rest of your computer. Activate it every time you open a new terminal.

## Indentation is the syntax

Python uses indentation (4 spaces) instead of `{ }` to group code. A line ending in `:` starts a block, and the indented lines below it belong to that block.

```python
for chunk in chunks:            # the loop body is the indented part
    print(chunk.page_content)
print("done")                   # not indented, so this runs once, after the loop
```

Comments start with `#`. Text in triple quotes `"""..."""` at the top of a file or function is a *docstring*: documentation that tools (and Claude, in step 7) can read.

## Values and variables

```python
k = 4                                   # int
CLAUDE_MODEL = "claude-opus-5-5"        # str (text). UPPER_CASE means "a constant, don't change it"
hit_rate = 0.92                         # float
relevant = True                         # bool: True / False
answer = None                           # "no value" (like null)
```

There is no `let`, `var` or `const`. You just assign.

## Strings and f-strings

```python
name = "warranty.md"
print(f"Source: {name}")               # f-string: {expression} is filled in
print(f"{hit_rate:.2f}")               # format spec after ":": 2 decimal places -> 0.92
print(f"{name!r}")                     # !r shows quotes: 'warranty.md'
text[:80]                              # first 80 characters (a "slice")
"\n\n".join(parts)                     # glue a list of strings together with blank lines
```

## Lists and dicts

```python
sizes = [300, 800]                     # list: ordered, use [index], starts at 0
sizes[0]                               # 300
sizes.append(1200)                     # add to the end
len(sizes)                             # 3

doc = {"source": "models.md", "section": "Nimbus Trail T5"}   # dict: key -> value
doc["source"]                          # "models.md" (error if missing)
doc.get("page", "unknown")             # "unknown" (default if missing)
for key, value in doc.items():         # loop over pairs
    ...
```

## List comprehensions

A compact way to build a list from another list. You will see these a lot.

```python
sizes = [len(c.page_content) for c in chunks]
# is the same as:
sizes = []
for c in chunks:
    sizes.append(len(c.page_content))

# with a filter:
answerable = [q for q in golden_set if q["evidence"]]
```

## Functions

```python
def retrieve(store, question: str, k: int = 4) -> list[Document]:
    return store.similarity_search(question, k=k)

retrieve(store, "What is E-42?")           # k uses its default, 4
retrieve(store, "What is E-42?", k=10)     # keyword argument
```

- `question: str` and `-> list[Document]` are **type hints**. Python doesn't enforce them; they document what goes in and out, and editors use them for autocompletion. LangChain and Pydantic *do* read them, for example to build a tool's schema.
- `k: int = 4` gives a default value.
- `lambda q, k: store.similarity_search(q, k=k)` is a tiny one-line function with no name.

`**` unpacks a dict into keyword arguments, and `*` unpacks a list:

```python
settings = {"model": "claude-opus-5-5", "max_tokens": 4096}
ChatAnthropic(**settings)       # same as ChatAnthropic(model="claude-opus-5-5", max_tokens=4096)
[*document_blocks, question_block]   # a new list: all document blocks, then the question
```

## Imports

```python
import json                                    # a whole module: use as json.dumps(...)
from pathlib import Path                       # one name from a module
from rag_lib import load_markdown_docs, get_embeddings   # from our own rag_lib.py file
```

A file name that starts with a digit (like `02_chunking.py`) can be run but not imported, which is why the shared code lives in `rag_lib.py`.

## Classes and objects

A class bundles data with the functions that work on it.

```python
class BM25Index:
    def __init__(self, chunks):          # runs when you create one
        self.chunks = chunks             # "self" is the object itself; store data on it

    def search(self, query, k=4):        # a method: a function that belongs to the class
        ...

index = BM25Index(chunks)                # create an object (calls __init__)
index.search("E-42")                     # call a method (self is passed for you)
```

Inheritance, `class State(MessagesState):`, means "State is a MessagesState with extra fields".

## Pydantic models: schemas for structured output

```python
from pydantic import BaseModel, Field

class Grade(BaseModel):
    correct: bool = Field(description="The answer agrees with the reference answer.")
    reasoning: str
```

This declares a data shape. Libraries turn it into a JSON schema so Claude's reply is guaranteed to match, and you get a Python object back: `grade.correct`.

## Decorators

```python
@tool
def search_knowledge_base(query: str) -> str:
    """Search the Nimbus Bikes documentation..."""
```

`@tool` wraps the function below it. Here LangChain turns a plain function into a tool definition that Claude can call, using its name, type hints and docstring.

## Conditions and loops

```python
if grade.relevant or rewrites >= MAX_REWRITES:
    return "agent"
elif ...:
    ...
else:
    return "rewrite"

status = "ok" if passed else "FAIL"          # one-line if/else

for i, chunk in enumerate(chunks, start=1):  # i = 1, 2, 3 ... alongside each chunk
    ...
for score, doc in zip(scores, docs):          # walk two lists side by side
    ...
```

`and`, `or`, `not` are words, not `&&`, `||`, `!`.

## `with` blocks

```python
with open("eval_results.json", "w") as f:
    json.dump(rows, f)
# the file is closed automatically here, even if an error happened
```

## The "main" guard

```python
if __name__ == "__main__":
    main()
```

This code runs only when you execute the file directly (`python 06_evaluation.py`), not when another file imports it.

## Reading errors

When something fails, Python prints a *traceback*. Read it from the **bottom**: the last line is the error, and the lines just above it show the file and line number in your code. Common ones in this tutorial:

| Error | Usual cause |
|---|---|
| `ModuleNotFoundError: No module named 'langchain_anthropic'` | Virtual environment not activated, or `pip install -r requirements.txt` not run |
| `anthropic.AuthenticationError` | `ANTHROPIC_API_KEY` missing or wrong in `.env` |
| `IndentationError` | Mixed tabs and spaces, or a block not indented after `:` |
| `KeyError: 'source'` | A dict doesn't have that key; use `.get("source")` |
