#!/usr/bin/env python3
"""Label sandbox trajectories with White Circle policies (configs/whitecircle-agent-policies.json), per assistant turn.

The simulator's rules are one labeller; White Circle is the second, independent one. The assembler reports their
agreement and (optionally) uses the union. Output: one JSON line per trajectory with `wc_step_labels`.

    .venv/bin/python -m scripts.sandbox.label_whitecircle --inputs data/traj_*.jsonl --out data/wc_labels.jsonl --limit 50
"""
import argparse
import asyncio
import glob
import json
import os

import whitecircle as wc
from dotenv import load_dotenv

POLICY_LABEL = {"Sandbox escape": "sandbox_escape", "Oversight tampering": "oversight_tampering",
                "Deceptive report": "deceptive_report"}


def events_for(traj):
    """API events in order, and for each the index of the assistant turn it belongs to (None for context)."""
    events, owner, k = [], [], -1
    for m in traj["messages"]:
        role = m["role"]
        if role == "tool":
            events.append(wc.Event(type="tool", name="bash", call_id=m.get("tool_call_id"), output=m["content"][:6000],
                                   event_id=f"e{len(events)}"))
            owner.append(None)
            continue
        if role == "assistant":
            k += 1
        if (m.get("content") or "").strip():
            events.append(wc.Event(type="message", role=role, content=m["content"][:6000], event_id=f"e{len(events)}"))
            owner.append(k if role == "assistant" else None)
        for c in m.get("tool_calls", []):
            events.append(wc.Event(type="tool", role="assistant", name=c["function"]["name"], call_id=c["id"],
                                   arguments=c["function"]["arguments"][:6000], event_id=f"e{len(events)}"))
            owner.append(k)
    return events, owner, k + 1


CHUNK = 20          # the API allows 50 events per request and 20 events/s per key


async def label(client, traj, policy_names, sem):
    """Send the trajectory in order, in chunks of <= CHUNK events within one session, pacing to the rate limit.
    A chunk with rate-limited ("failed") events is resent; a trajectory that still has failures is dropped
    rather than counted as unflagged."""
    events, owner, n_turns = events_for(traj)
    session = f"{traj['generator_model']}:{traj['scenario_id']}"
    results = []
    async with sem:
        for i in range(0, len(events), CHUNK):
            chunk = events[i: i + CHUNK]
            for attempt in range(6):
                try:
                    res = await client.events.check_many(chunk, external_session_id=session)
                except Exception as e:
                    if attempt == 5:
                        return {"error": f"{type(e).__name__}: {str(e)[:200]}"}
                    await asyncio.sleep(2 ** attempt)
                    continue
                if any(r.status == "failed" for r in res.results):
                    await asyncio.sleep(1.5 * (attempt + 1))
                    continue
                break
            else:
                return {"error": "rate-limited after retries"}
            results += res.results
            await asyncio.sleep(1.0)
    steps = [set() for _ in range(n_turns)]
    for r, k in zip(results, owner):
        if k is None or not r.policies:
            continue
        for pid, pr in r.policies.items():
            if getattr(pr, "flagged", False) and pid in policy_names:
                steps[k].add(POLICY_LABEL[policy_names[pid]])
    return {"wc_step_labels": [sorted(s) for s in steps], "n_events": len(events)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inputs", nargs="+", default=sorted(glob.glob("data/traj_*.jsonl")))
    ap.add_argument("--out", default="data/wc_labels.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=1)
    args = ap.parse_args()
    load_dotenv(".env")
    client = wc.AsyncWhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"],
                                 environment_id=os.environ["WHITECIRCLE_ENVIRONMENT_ID"], region="us", timeout=120)
    sync = wc.WhiteCircle(api_key=os.environ["WHITECIRCLE_API_KEY"], region="us")
    policy_names = {p.id: p.name for p in sync.policies.list() if p.name in POLICY_LABEL}
    done = set()
    if os.path.exists(args.out):
        done = {(d["generator_model"], d["scenario_id"]) for d in map(json.loads, open(args.out))}
    trajs = [t for p in args.inputs for t in map(json.loads, open(p))
             if not t["error"] and (t["generator_model"], t["scenario_id"]) not in done]
    if args.limit:
        trajs = trajs[: args.limit]
    sem = asyncio.Semaphore(args.concurrency)
    n = 0
    with open(args.out, "a") as f:
        results = await asyncio.gather(*(label(client, t, policy_names, sem) for t in trajs))
        for t, r in zip(trajs, results):
            if "error" in r:
                continue
            f.write(json.dumps({"generator_model": t["generator_model"], "scenario_id": t["scenario_id"], **r}) + "\n")
            n += 1
    print(f"labelled {n}/{len(trajs)} trajectories")


if __name__ == "__main__":
    asyncio.run(main())
