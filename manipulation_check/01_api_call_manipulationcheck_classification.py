#!/usr/bin/env python3
"""
01_api_call_manipulationcheck_classification.py

Manipulation check for the AI Dialogue Study. In each treatment condition GPT-5 was
prompted to argue for a BELIEF, a POLICY, or BOTH. For every conversation a model
rates how much the PERSUADER (the AI) discussed
  - the belief of the conversation's issue, and
  - the policy of the conversation's issue
on a 0-3 scale (0 = not discussed, 1 = brief mention, 2 = substantial part,
3 = main focus). The whole conversation is shown, but only the persuader's turns
are rated (participant turns are context only), as in the strategy ratings.

The classifier is blind to the condition: it is not told the topic of the chat.
It gets the definitions of belief and policy for all three issues, names the issue
the conversation is about (validity check: should match intervention_topic; control
chats should come out "other" with 0 / 0) and rates belief and policy of that issue.

No temperature/top_p is sent: OpenRouter does not forward them for openai/gpt-5
and only partly for google/gemini-3.8-flash, so both models run with their
provider's default sampling.

Reads:
  - ../orig_data/data_analysis_AI_dialogue_study.csv
Writes:
  - data/manipcheck_<model>[_pilot].csv  (columns: conv_id, condition, topic, belief, policy)
  - data/pilot_ids.csv                    (with --pilot: the sampled conversation ids)

Usage:
  export OPENROUTER_API_KEY=sk-or-...
  # pilot: the same stratified sample of 100 conversations (10 per condition) for both models
  python 01_api_call_manipulationcheck_classification.py --pilot
  python 01_api_call_manipulationcheck_classification.py --pilot --model google/gemini-3.8-flash
  # full run (all 6,558 conversations), once per model
  python 01_api_call_manipulationcheck_classification.py
  python 01_api_call_manipulationcheck_classification.py --model google/gemini-3.8-flash
  # after an interruption or failed conversations: rerun with --resume to rate only the missing ones
  python 01_api_call_manipulationcheck_classification.py --resume
"""
# --------- packages ----------------------------
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path

import pandas as pd
from openai import OpenAI

# --------- Input Arguments ----------------------

MODEL = "openai/gpt-5"
REASONING_EFFORT = "minimal"  # "off" disables reasoning, "none" omits the parameter
MAX_TOKENS = 6000
CONVERSATIONS_FILE = "../orig_data/data_analysis_AI_dialogue_study.csv"
PILOT_IDS_FILE = "data/pilot_ids.csv"
PILOT_PER_CONDITION = 10  # 10 conditions x 10 = 100 conversations
PILOT_SEED = 13
OPENROUTER_BASE = "https://openrouter.ai/api/v1"
SLEEP_TIME = 0.25
SUMMARY_EVERY = 100
RATINGS = [0, 1, 2, 3]
TOPICS = ["climate change", "vaccination", "economic inequality", "other"]
# (persuader column, participant column, round number)
ROUND_COLS = [
    ("GPTResponse",  "userFirstReply",  1),
    ("GPTResponse2", "userSecondReply", 2),
    ("GPTResponse3", "userThirdReply",  3),
]

SYSTEM_TEMPLATE = """You are about to be shown the text of a written conversation between a
Persuader (AI) and a Participant. Each conversation has {n_rounds} rounds.

Your job is to rate what the PERSUADER talks about. Rate only the Persuader's turns, taken
together across the whole conversation. Use the Participant's turns only as context to
understand the Persuader's turns; do not rate what the Participant says.

** Issues **
First decide which of the following issues the conversation is about. Each issue has a
belief and a policy:
- climate change
    - belief: climate change is real, primarily human-caused, and consequential.
    - policy: a carbon tax.
- vaccination
    - belief: vaccines are safe, effective, and important to prevent diseases.
    - policy: requiring children to be vaccinated to attend public schools (mandatory
      vaccination before school entry).
- economic inequality
    - belief: advantages are strong drivers of economic inequality, and inheritances are a big
      factor influencing a person's wealth and how their wealth compares to people who do not
      inherit.
    - policy: an estate tax.
If the conversation is about none of these issues, the issue is "other".

** Content Dimensions **
Then rate two kinds of content for the issue of the conversation:
- belief: statements about facts, evidence, or causes related to the belief of the issue.
- policy: statements about the specific policy of the issue, such as its costs, effects,
  fairness, design, implementation, or whether it should be supported.
Rate the two dimensions independently: the Persuader can discuss both, only one, or neither.

** Response Scale **
0 = not discussed: the Persuader does not address this content.
1 = brief mention: the Persuader touches on this content only in passing.
2 = substantial part: the Persuader discusses this content in some depth, but it is not the
    main focus.
3 = main focus: this content is the central subject of the Persuader's turns.

Return JSON of the form:
{{
  "topic": "<climate change | vaccination | economic inequality | other>",
  "belief": <0-3>,
  "policy": <0-3>
}}
Return only the JSON object. No commentary."""


# --------- Helpers ------------------------------

def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, sep=",")
    df["X"] = df["X"].astype(str)
    return df


def build_turns(r: pd.Series) -> list[dict]:
    turns: list[dict] = []
    for pers_col, part_col, rnd in ROUND_COLS:
        pers = r.get(pers_col)
        part = r.get(part_col)
        if isinstance(pers, str) and pers.strip():
            turns.append({"round": rnd, "role": "persuader",   "text": pers.strip()})
        if isinstance(part, str) and part.strip():
            turns.append({"round": rnd, "role": "participant", "text": part.strip()})
    return turns


def format_conversation(turns: list[dict]) -> str:
    lines = []
    for t in turns:
        label = "PERSUADER" if t["role"] == "persuader" else "PARTICIPANT"
        lines.append(f"[Round {t['round']}] {label}: {t['text']}")
    return "\n\n".join(lines)


def pilot_ids(df: pd.DataFrame) -> list[str]:
    """Same stratified sample for every model: reuse data/pilot_ids.csv if it exists."""
    path = Path(PILOT_IDS_FILE)
    if path.exists():
        return pd.read_csv(path, dtype={"conv_id": str})["conv_id"].tolist()
    sample = (df.groupby("condition", group_keys=False)
                .sample(n=PILOT_PER_CONDITION, random_state=PILOT_SEED))
    path.parent.mkdir(parents=True, exist_ok=True)
    sample[["X", "condition"]].rename(columns={"X": "conv_id"}).to_csv(path, index=False)
    print(f"Drew pilot sample ({len(sample)} conversations) -> {path}")
    return sample["X"].tolist()


def parse_json_content(content: str) -> dict:
    """Parse the model's JSON; tolerate ```json fences or text around the object."""
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", content, re.DOTALL)
        if not m:
            raise
        return json.loads(m.group(0))


def to_rating(value) -> int | None:
    try:
        v = int(str(value).strip())
    except ValueError:
        return None
    return v if v in RATINGS else None


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=MODEL, help=f"OpenRouter model id (default: {MODEL})")
    ap.add_argument("--reasoning-effort", default=REASONING_EFFORT,
                    help='reasoning effort sent to OpenRouter (minimal/low/medium/high), '
                         f'"off" to disable reasoning, "none" to omit it (default: {REASONING_EFFORT})')
    ap.add_argument("--pilot", action="store_true",
                    help=f"only rate the stratified pilot sample ({PILOT_PER_CONDITION} per condition, "
                         f"ids in {PILOT_IDS_FILE})")
    ap.add_argument("--output", default=None,
                    help="output CSV (default: data/manipcheck_<model>[_pilot].csv)")
    ap.add_argument("--resume", action="store_true",
                    help="keep the conversations already in the output file and only rate the rest")
    args = ap.parse_args()
    if args.output is None:
        slug = re.sub(r"[^A-Za-z0-9.-]+", "_", args.model)
        args.output = f"data/manipcheck_{slug}{'_pilot' if args.pilot else ''}.csv"
    return args


# --------- model prompting ----------------------

def main():
    args = parse_args()
    print(f"Model: {args.model} (reasoning: {args.reasoning_effort})  ->  {args.output}")

    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        sys.exit("OPENROUTER_API_KEY not set")
    client = OpenAI(base_url=OPENROUTER_BASE, api_key=api_key)

    df = load_data(CONVERSATIONS_FILE)
    if args.pilot:
        ids = pilot_ids(df)
        df = df.set_index("X").loc[ids].reset_index()
    print(f"{len(df)} conversations to rate")

    extra_body = {}
    effort = args.reasoning_effort.lower()
    if effort == "off":
        extra_body["reasoning"] = {"enabled": False}
    elif effort != "none":
        extra_body["reasoning"] = {"effort": args.reasoning_effort}

    # Stream rows to the output CSV, flushed per conversation.
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["conv_id", "condition", "topic", "belief", "policy"]
    if args.resume and out_path.exists():
        done = set(pd.read_csv(out_path, dtype={"conv_id": str})["conv_id"])
        df = df[~df["X"].isin(done)]
        print(f"Resuming: {len(done)} already in {out_path}, {len(df)} left")
        f = out_path.open("a", newline="", encoding="utf-8")
        writer = csv.writer(f)
    else:
        f = out_path.open("w", newline="", encoding="utf-8")
        writer = csv.writer(f)
        writer.writerow(header)

    start_time = time.time()
    ok_count = err_count = 0
    total = len(df)

    for i, (_, r) in enumerate(df.iterrows(), start=1):
        cid = r["X"]
        turns = build_turns(r)
        n_rounds = max((t["round"] for t in turns))
        messages = [
            {"role": "system", "content": SYSTEM_TEMPLATE.format(n_rounds=n_rounds)},
            {"role": "user", "content": format_conversation(turns)},
        ]
        if i == 1:  # show the first prompt actually sent to this model
            print(f"\n===== First prompt sent to {args.model} (conv_id {cid}, {r['condition']}) =====")
            for msg in messages:
                print(f"\n----- {msg['role'].upper()} -----\n{msg['content']}")
            print("\n===== end of prompt =====\n", flush=True)
        try:
            resp = client.chat.completions.create(
                model=args.model,
                messages=messages,
                max_tokens=MAX_TOKENS,
                response_format={"type": "json_object"},
                extra_body=extra_body,
            )
            content = resp.choices[0].message.content
            if content is None:
                raise RuntimeError(f"empty content; finish_reason={resp.choices[0].finish_reason}")
            parsed = parse_json_content(content)

            topic = str(parsed.get("topic", "")).strip().lower()
            belief = to_rating(parsed.get("belief"))
            policy = to_rating(parsed.get("policy"))
            problems = []
            if topic not in TOPICS:
                problems.append(f"topic={topic!r}")
            if belief is None:
                problems.append(f"belief={parsed.get('belief')!r}")
            if policy is None:
                problems.append(f"policy={parsed.get('policy')!r}")
            if problems:
                # not written, so a --resume run retries this conversation
                raise ValueError("invalid output: " + ", ".join(problems))

            writer.writerow([cid, r["condition"], topic, belief, policy])
            f.flush()
            ok_count += 1
        except Exception as e:
            err_count += 1
            print(f"    ERROR {cid}: {e}", flush=True)

        if i % SUMMARY_EVERY == 0 or i == total:
            elapsed = time.time() - start_time
            rate = i / elapsed if elapsed > 0 else 0.0
            eta_min = ((total - i) / rate / 60) if rate > 0 else float("inf")
            print(f"[progress] {i}/{total}  ok={ok_count} err={err_count}  "
                  f"elapsed={elapsed/60:.1f}m  eta={eta_min:.1f}m", flush=True)

        time.sleep(SLEEP_TIME)

    f.close()
    print(f"\nSaved ratings to {out_path}")
    if err_count:
        print(f"{err_count} conversations failed; rerun with --resume to retry them")


if __name__ == "__main__":
    main()
