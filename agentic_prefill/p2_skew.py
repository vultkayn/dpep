"""The skewed client of agentic_prefill/native/p2_check.sh: attention-DP replicas that prefill the same number of new
tokens after very different cached contexts, the case DP prefill cost balancing (phase 2 of the ATOM PrefillDelayer
port) is for. aiohttp only (SGLang's venv has it), no ivsg plugin: the contexts are computed, not mocked.
    python -m agentic_prefill.p2_skew --url http://127.0.0.1:30000 --output-file <arm>/skew.json [--duration-s 90]

Replica r is given contexts of CONTEXTS[r] tokens, one per slot: SLOTS requests (routed_dp_rank r, 1 output token)
compute them into its prefix cache, not measured. Then, for duration_s, each slot sends turns one after the other: its
context, then NEW_TOKENS fresh random ids, OUTPUT_TOKENS output tokens, greedy, streamed. A turn's context never grows,
so a replica's chunks keep their contexts; with two slots a replica's decode usually waits for (separate batching) or
shares (mixed) the other slot's chunks. Both arms of a comparison send the same ids per (replica, slot, turn); a faster
engine sends more turns.

Writes one JSON object: duration_s, and replicas: per replica context, turns, ttft_ms and itl_ms [p50, p99] (a turn's
gaps between its output tokens; a server-sent event with k tokens counts once), cached_share (the least share of its
context a turn found cached), wrong_rank (turns another replica ran). Exits 1 if a request fails."""
import argparse
import asyncio
import json
import random
import time
from pathlib import Path

CONTEXTS = (2048, 16384, 32768, 65536)   # per replica; the last one's chunks are the costliest. 2 x 64K is the largest
                                         # replica's KV need (~140K tokens with its turns)
SLOTS = 2
NEW_TOKENS = 4096                        # 8 chunks of 512
OUTPUT_TOKENS = 64
TOKEN_IDS = (1000, 100_000)              # Qwen3's ordinary ids
SEED = 0


def token_ids(*key: int, n_tokens: int) -> list[int]:
    """Random ids, deterministic in the key."""
    rng = random.Random(f"p2-skew-{SEED}-{key}")
    return [rng.randrange(*TOKEN_IDS) for _ in range(n_tokens)]


def percentile(values: list[float], q: float) -> float | None:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))] if ordered else None


async def generate(session, url: str, rank: int, ids: list[int], output_tokens: int) -> dict:
    """One streamed request pinned to the replica: {ttft_ms, gaps_ms, meta_info}; fails if it did not complete."""
    body = {"input_ids": ids, "stream": True, "routed_dp_rank": rank,
            "sampling_params": {"max_new_tokens": output_tokens, "ignore_eos": True, "temperature": 0}}
    sent, arrivals, done, meta_info = time.monotonic(), [], 0, {}
    async with session.post(f"{url}/generate", json=body) as response:
        response.raise_for_status()
        async for line in response.content:
            payload = line.removeprefix(b"data: ").strip()
            if not line.startswith(b"data: ") or payload == b"[DONE]":
                continue
            event = json.loads(payload)
            assert "error" not in event, event
            meta_info = event["meta_info"]
            if meta_info["completion_tokens"] > done:   # cumulative, whether or not the stream is incremental
                done = meta_info["completion_tokens"]
                arrivals.append(time.monotonic())
    assert done == output_tokens, (f"{done} of {output_tokens} output tokens", meta_info)
    return {"ttft_ms": (arrivals[0] - sent) * 1e3, "meta_info": meta_info,
            "gaps_ms": [(after - before) * 1e3 for before, after in zip(arrivals, arrivals[1:])]}


async def run(url: str, duration_s: float, contexts: tuple[int, ...] = CONTEXTS, new_tokens: int = NEW_TOKENS) -> dict:
    import aiohttp
    turns = {rank: [] for rank in range(len(contexts))}
    bases = {(rank, slot): token_ids(rank, slot, n_tokens=context)
             for rank, context in enumerate(contexts) for slot in range(SLOTS)}

    async def slot_turns(session, rank: int, slot: int, end: float) -> None:
        turn = 0
        while time.monotonic() < end:
            fresh = token_ids(rank, slot, turn, n_tokens=new_tokens)
            turns[rank].append(await generate(session, url, rank, bases[rank, slot] + fresh, OUTPUT_TOKENS))
            turn += 1

    timeout = aiohttp.ClientTimeout(total=None)
    async with aiohttp.ClientSession(timeout=timeout, read_bufsize=2 ** 22) as session:
        async with session.post(f"{url}/flush_cache") as response:
            response.raise_for_status()
        await asyncio.gather(*(generate(session, url, rank, ids, 1) for (rank, _), ids in bases.items()))
        end = time.monotonic() + duration_s
        await asyncio.gather(*(slot_turns(session, rank, slot, end) for rank, slot in bases))
    replicas = []
    for rank, context in enumerate(contexts):
        ttfts = [turn["ttft_ms"] for turn in turns[rank]]
        gaps = [gap for turn in turns[rank] for gap in turn["gaps_ms"]]
        metas = [turn["meta_info"] for turn in turns[rank]]
        replicas.append({"replica": rank, "context": context, "turns": len(ttfts),
                         "ttft_ms": [percentile(ttfts, 0.5), percentile(ttfts, 0.99)],
                         "itl_ms": [percentile(gaps, 0.5), percentile(gaps, 0.99)],
                         "cached_share": min((meta["cached_tokens"] / context for meta in metas), default=None),
                         "wrong_rank": sum(meta.get("dp_rank", rank) not in (rank, None) for meta in metas)})
    return {"duration_s": duration_s, "new_tokens": new_tokens, "output_tokens": OUTPUT_TOKENS, "replicas": replicas}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--url", required=True)
    parser.add_argument("--output-file", type=Path, required=True)
    parser.add_argument("--duration-s", type=float, default=90.0)
    arguments = parser.parse_args()
    result = asyncio.run(run(arguments.url, arguments.duration_s))
    arguments.output_file.write_text(json.dumps(result) + "\n")
    print(json.dumps(result, indent=1))
