# AI assistant for the forecast

`ask.py` lets you ask questions about the forecaster's results in plain English, for example:

```
$ python ask.py "Which areas were riskiest in the week of 2024-07-22, and did they burn?"
  [tool] top_risk_cells({"week": "2024-07-22", "n": 10})
The ten highest-risk cells that week were ...
```

It uses the Claude API with **tool use**: the model never reads the CSV files and never makes up numbers. It picks a Python function to call, our code runs it on the real results, and the model writes the answer from what came back.

## How it works

```
question ──► Claude API (question + system prompt + list of tools)
                │
                ├─ "call week_summary(week=2024-07-22)"   (stop_reason = tool_use)
                ▼
         assistant/tools.py runs the function on test_predictions.csv
                │
                └─ result sent back as a tool_result ──► Claude API
                                                            │
                                       plain-English answer (stop_reason = end_turn)
```

| File | What it does |
|---|---|
| `assistant/tools.py` | Five functions over `metrics.csv` and `test_predictions.csv`, plus the JSON schemas that tell the model what each one takes. Runs with no API key: `python -m assistant.tools`. |
| `assistant/agent.py` | The loop: send, run the tools the model asks for, send the results back, stop when it answers in text. At most 8 rounds per question. |
| `ask.py` | Command line: one question, or a chat that keeps the conversation. |
| `tests/test_assistant.py` | Tests the tools on the real CSVs, and the loop with a fake API client, so `pytest` needs no key and costs nothing. |

Design choices worth knowing:

- **Tools instead of pasting data into the prompt.** 47,000 prediction rows would be expensive to send and the model could misread them. A tool returns only the few numbers the question needs, computed by pandas.
- **Strict schemas** (`"strict": true`, `additionalProperties: false`) so the model's arguments always match what the function takes. `run_tool` still checks them, and errors (like a date outside 2023 to 2025) go back to the model as `is_error` so it can fix the call or explain.
- **The client is passed in** to `ask()`, which is what lets the tests swap in a fake one.
- **Safety stop:** anything other than `tool_use` or `end_turn` (for example a refusal or hitting the token limit) raises an error instead of running half a tool call.

## Running it

```bash
pip install -r requirements.txt
pytest                      # no key needed
python -m assistant.tools   # see the raw tool output, no key needed

ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
python ask.py "How much better is the model than the climatology baseline?"
python ask.py               # chat mode
```

The API is paid per use. A question with one or two tool calls is a few cents on `claude-opus-5-6`. Never commit a key: it is read from your environment, and `.gitignore` already skips `.env` files if you use one.

## Your part: `watch_list_check`

`assistant/tools.py` has a function stub, `watch_list_check(week, n=20)`, marked `TODO(Raki)`. It answers "of the 20 cells the model flagged for this week, how many actually burned?", the README's watch-list idea for a single week.

1. Write the function (the docstring shows the return shape; `top_risk_cells` and `week_summary` do most of the work).
2. Add it to the `TOOLS` dict with a description and an input schema, like `top_risk_cells`.
3. Add a test in `tests/test_assistant.py` (check that `hits` is never more than `watch_list_size` or `cells_that_burned`).
4. Ask: `python ask.py "How good was the watch list in the week of 2024-07-22?"` and check that it calls your tool.

## Questions to try

- How much better is the model than the two baselines, and where is it weakest?
- What did the model expect for the week of 2024-07-22, and what actually happened?
- How risky is the area around 39.7, -121.6 (Paradise) across the test years?
- What are the 5 riskiest cells for the first week of August 2025?
