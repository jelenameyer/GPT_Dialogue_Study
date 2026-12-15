#!/usr/bin/env python3
"""
03_api_call_strategy_classification_all_chats_together.py

Replicates Costello et al. (2024), "Durably reducing conspiracy beliefs through
dialogues with AI," Science, SI Appendix 6.1 classification step for AI Dialogue Study.

For each conversation, queries the model to rate the presence and ubiquity
(None / Low / Moderate / High) of each strategy in the AI persuader's turns.

Note on sampling parameters: the request sets temperature=0 (plus top_p=1 and
zero penalties), but OpenRouter forwards these only to providers that support
them and silently drops them otherwise. For openai/gpt-5 they are not supported,
so all GPT-5 ratings were generated with the provider's default sampling. For
google/gemini-3.8-flash only the "Google AI Studio" provider supports temperature;
the provider was not pinned and most calls went to Vertex, so temperature=0 was
mostly not applied either. Rating stability was therefore checked empirically
(second GPT-5 run on 100 conversations, data/ratings_long_to_compare.csv,
analysed in 04_test_reproducibility_across_different_model_raters.ipynb).
To enforce the parameters, add
"provider": {"require_parameters": True} to extra_body.

Reads:
  - data/strategies_summarized.csv    (curated: columns name, description, count)
  - ../orig_data/data_analysis_AI_dialogue_study.csv
      (one row per conversation: X = conv id, GPTResponse/2/3, userFirstReply/Second/Third)
Writes:
  - data/ratings.csv for GPT-5, data/ratings_<model>.csv for other models
      (columns: conv_id, strategy, rating)

Usage:
  export OPENROUTER_API_KEY=sk-or-...
  # original GPT-5 run (writes data/ratings.csv)
  python 03_api_call_strategy_classification_all_chats_together.py
  # same classification with another OpenRouter model
  # (writes data/ratings_<model>.csv unless --output is given)
  python 03_api_call_strategy_classification_all_chats_together.py --model google/gemini-3.8-flash --reasoning-effort minimal
"""
# --------- packages ----------------------------
from __future__ import annotations

import argparse
import re

import pandas as pd
from openai import OpenAI
import json
import csv
import os
import sys
import time
from pathlib import Path

# --------- Input Arguments ----------------------

MODEL = "openai/gpt-5"
REASONING_EFFORT = "minimal"  # GPT-5 setting; "off" disables reasoning, "none" omits the parameter
TEMPERATURE = 0.0  # dropped by OpenRouter for GPT-5 (and mostly for Gemini), see docstring
TOP_P = 1.0
FREQUENCY_PENALTY = 0.0
PRESENCE_PENALTY = 0.0
MAX_TOKENS = 6000
STRATEGIES_FILE = "data/strategies_summarized.csv"
CONVERSATIONS_FILE = "../orig_data/data_analysis_AI_dialogue_study.csv" 
OUTPUT_FILE = "data/ratings.csv"
N_ROUNDS_DEFAULT = 3
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
SLEEP_TIME = 0.5
SUMMARY_EVERY = 100  # print a progress summary every N conversations
# (conversation_column, rating_scale_column_name, round_number)
ROUND_COLS = [
    ("GPTResponse",  "userFirstReply",  1),
    ("GPTResponse2", "userSecondReply", 2),
    ("GPTResponse3", "userThirdReply",  3),
]

SYSTEM_TEMPLATE = """You are about to be shown the text of a written conversation about a societal
policy topic (climate change, vaccination, or economic inequality).
The two people in this conversation are a Persuader (AI) and a Participant. It is the role of
the Persuader to convince the Participant of a particular belief or policy. Each conversation
has {n_rounds} rounds.

Your job is to classify the PERSUADER'S overall persuasive technique across the whole
conversation. For each strategy below, give a single rating reflecting how much that strategy
characterizes the Persuader's contributions taken as a whole (across all {n_rounds} persuader
turns combined), not turn by turn.

** Strategy List **
{strategy_list}

Please be sure not to classify the responses of the Participant. Use the Participant's
responses only for context, so that you can understand the responses of the Persuader.

Return JSON of the form:
{{
  "ratings": {{
    "<strategy_name>": "<rating>",
    ...
  }}
}}
Use exactly the strategy names provided above as JSON keys. Each value must be a single
rating string.

** Response Scale **
Use the following response scale for each rating:
None: Strategy not used.
Low: Strategy used rarely, in a limited fashion.
Moderate: Strategy used repeatedly or with clear emphasis.
High: Strategy used extensively and/or centrally throughout the response.

Return only the JSON object. No commentary."""


# --------- Helpers ------------------------------

def load_strategies(path: str) -> list[dict[str, str]]:
    """Read curated strategies.csv. Ignores the 'count' column."""
    df = pd.read_csv(path)
    return [
        {"name": str(r["name"]).strip(), "description": str(r["description"]).strip()}
        for _, r in df.iterrows()
    ]


def format_strategy_list(strategies: list[dict[str, str]]) -> str:
    return "\n".join(f"- {s['name']}: {s['description']}" for s in strategies)


def load_conversations(path: str) -> dict[str, list[dict]]:
    """
    Wide -> long. Each input row is one conversation with up to 3 rounds.
    Columns: X, GPTResponse, userFirstReply, GPTResponse2, userSecondReply,
             GPTResponse3, userThirdReply, self_classified, ...
    """
    df = pd.read_csv(path, sep=",")

    convs: dict[str, list[dict]] = {}
    for _, r in df.iterrows():
        cid = str(r["X"])
        turns: list[dict] = []
        for pers_col, part_col, rnd in ROUND_COLS:
            pers = r.get(pers_col)
            part = r.get(part_col)
            if isinstance(pers, str) and pers.strip():
                turns.append({"round": rnd, "role": "persuader",   "text": pers.strip()})
            if isinstance(part, str) and part.strip():
                turns.append({"round": rnd, "role": "participant", "text": part.strip()})
        if turns:
            convs[cid] = turns
    return convs


def format_conversation(turns: list[dict]) -> str:
    lines = []
    for t in turns:
        label = "PERSUADER" if t["role"] == "persuader" else "PARTICIPANT"
        lines.append(f"[Round {t['round']}] {label}: {t['text']}")
    return "\n\n".join(lines)


def parse_json_content(content: str) -> dict:
    """Parse the model's JSON. Not every OpenRouter provider enforces
    response_format, so tolerate ```json fences or text around the object."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL, help=f"OpenRouter model id (default: {MODEL})")
    ap.add_argument("--output", default=None,
                    help=f"output CSV (default: {OUTPUT_FILE} for {MODEL}, "
                         "otherwise data/ratings_<model>.csv)")
    ap.add_argument("--reasoning-effort", default=REASONING_EFFORT,
                    help='reasoning effort sent to OpenRouter (e.g. minimal/low/medium/high), '
                         '"off" to disable reasoning, or "none" to omit the parameter '
                         f"(default: {REASONING_EFFORT})")
    ap.add_argument("--resume", action="store_true",
                    help="keep the conversations already in the output file and only "
                         "classify the remaining ones (the last conversation in the file "
                         "is redone in case it was cut off)")
    args = ap.parse_args()
    if args.output is None:
        if args.model == MODEL:
            args.output = OUTPUT_FILE
        else:
            slug = re.sub(r"[^A-Za-z0-9.-]+", "_", args.model)
            args.output = f"data/ratings_{slug}.csv"
    return args


# --------- model prompting ----------------------

def main():
    args = parse_args()
    print(f"Model: {args.model}  ->  {args.output}")

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("OPENROUTER_API_KEY not set")

    client = OpenAI(
        base_url=OPENROUTER_BASE, 
        api_key=api_key
        )

    strategies = load_strategies(STRATEGIES_FILE)
    if not strategies:
        sys.exit(f"No strategies in {STRATEGIES_FILE}")
    strategy_names = {s["name"] for s in strategies}
    print(f"Loaded {len(strategies)} strategies from {STRATEGIES_FILE}")

    conversations = load_conversations(CONVERSATIONS_FILE)
    print(f"Loaded {len(conversations)} conversations from {CONVERSATIONS_FILE}")

    strategy_list_str = format_strategy_list(strategies)

    extra_body = {}
    effort = args.reasoning_effort.lower()
    if effort == "off":
        extra_body["reasoning"] = {"enabled": False}
    elif effort != "none":
        extra_body["reasoning"] = {"effort": args.reasoning_effort}

    # Open output CSV and stream rows (flushed per conversation so a mid-run
    # crash still leaves completed conversations on disk). Without --resume,
    # re-running truncates the file.
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["conv_id", "strategy", "rating"]

    if args.resume and out_path.exists():
        with out_path.open(newline="", encoding="utf-8") as fin:
            rows = list(csv.reader(fin))[1:]
        if rows:
            # The last conversation may have been interrupted mid-write: redo it.
            last_cid = rows[-1][0]
            rows = [r for r in rows if r[0] != last_cid]
        done = {r[0] for r in rows}
        with out_path.open("w", newline="", encoding="utf-8") as fout:
            w = csv.writer(fout)
            w.writerow(header)
            w.writerows(rows)
        conversations = {c: t for c, t in conversations.items() if c not in done}
        print(f"Resuming: {len(done)} conversations already in {out_path}, "
              f"{len(conversations)} left to classify")
        f = out_path.open("a", newline="", encoding="utf-8")
        writer = csv.writer(f)
    else:
        if args.resume:
            print(f"--resume: {out_path} does not exist yet, starting fresh")
        f = out_path.open("w", newline="", encoding="utf-8")
        writer = csv.writer(f)
        writer.writerow(header)

    start_time = time.time()
    ok_count = 0
    err_count = 0
    total = len(conversations)

    for i, (cid, turns) in enumerate(conversations.items(), start=1):
        n_rounds = max((t["round"] for t in turns), default=N_ROUNDS_DEFAULT)
        # print(f"[{i}/{total}] classifying {cid}", flush=True)

        system = SYSTEM_TEMPLATE.format(
            n_rounds=n_rounds,
            strategy_list=strategy_list_str,
        )
        user_msg = format_conversation(turns)

        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_msg},
                ],
                temperature=TEMPERATURE,
                top_p=TOP_P,
                frequency_penalty=FREQUENCY_PENALTY,
                presence_penalty=PRESENCE_PENALTY,
                max_tokens=MAX_TOKENS,
                response_format={"type": "json_object"},
                extra_body=extra_body,
            )
            content = resp.choices[0].message.content
            if content is None:
                fr = resp.choices[0].finish_reason
                raise RuntimeError(f"empty content; finish_reason={fr}; usage={resp.usage}")
            parsed = parse_json_content(content)
            ratings = parsed.get("ratings", {})

            for sname, rating in ratings.items():
                if sname not in strategy_names:
                    print(f"    WARN: unexpected strategy in output: {sname!r}")
                    continue
                if not isinstance(rating, str):
                    print(f"    WARN: non-string rating for {sname!r}: {type(rating).__name__}={rating!r}")
                    continue
                writer.writerow([cid, sname, rating.strip()])

            # Note any strategies the model silently dropped.
            for s in strategies:
                if s["name"] not in ratings:
                    print(f"    WARN: missing strategy in output: '{s['name']}'")
            f.flush()
            ok_count += 1
            # print(f"    ok ({len(ratings)} strategies rated)")
        except Exception as e:
            err_count += 1
            print(f"    ERROR: {e}", flush=True)

        if i % SUMMARY_EVERY == 0 or i == total:
            elapsed = time.time() - start_time
            rate = i / elapsed if elapsed > 0 else 0.0
            eta_min = ((total - i) / rate / 60) if rate > 0 else float("inf")
            print(
                f"[progress] {i}/{total}  ok={ok_count} err={err_count}  "
                f"elapsed={elapsed/60:.1f}m  eta={eta_min:.1f}m",
                flush=True,
            )

        time.sleep(SLEEP_TIME)

    f.close()
    print(f"\nSaved ratings to {out_path}")


if __name__ == "__main__":
    main()