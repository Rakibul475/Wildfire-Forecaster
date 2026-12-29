"""Ask questions about the wildfire forecast in plain English.

    ant auth login            # or: export ANTHROPIC_API_KEY=...
    python ask.py "Which areas were riskiest in the week of 2024-07-22?"
    python ask.py             # chat until you type quit

Each question costs a few cents of API use. Run forecast.py first if the CSVs are missing.
"""
import sys

import anthropic

from assistant.agent import ask


def main():
    client = anthropic.Anthropic()
    if len(sys.argv) > 1:
        answer, _ = ask(" ".join(sys.argv[1:]), client, log=print)
        print(answer)
        return
    history = []
    print("Ask about the wildfire forecast (type quit to stop).")
    while True:
        try:
            q = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit", ""}:
            break
        answer, history = ask(q, client, history=history, log=print)
        print(answer)


if __name__ == "__main__":
    try:
        main()
    except anthropic.AuthenticationError:
        sys.exit("No valid API credentials. Run `ant auth login` or set ANTHROPIC_API_KEY.")
    except anthropic.RateLimitError:
        sys.exit("Rate limited by the API. Wait a minute and try again.")
    except anthropic.APIConnectionError:
        sys.exit("Could not reach the API. Check your internet connection.")
    except anthropic.APIStatusError as e:
        sys.exit(f"API error {e.status_code}: {e.message}")
