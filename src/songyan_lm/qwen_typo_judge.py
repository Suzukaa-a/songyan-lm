"""
Batch homophone typo verifier using Qwen3.5-35B-A3B (vLLM on Colab G4 / A100).

Design safeguards for Qwen3.5 knowledge cutoff (~late 2025):
  1. Hotword Shield runs BEFORE this script: 2025-2026 hotwords, memes, and trending
     domain terms are already exempted so Qwen never misclassifies new slang as typos.
  2. Conservative prompt: instructs Qwen to mark TYPO *only* for unambiguous Chinese
     homophone/spelling errors, and mark VALID for any colloquialism, dialect, proper noun,
     abbreviation, or plausible new internet term.
  3. High-throughput multi-batch inference via vLLM (single-token output: 'T' or 'V').
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

SYSTEM_PROMPT = (
    "你是中文输入法词库审核专家。给定一个候选片段和它的同音高频对照词，判断候选片段是否为明显的中文同音错别字。\n"
    "严格规则：\n"
    "1. 只有当候选片段在现代中文里几乎必然是笔误/错别字（例如「以经」←「已经」、「因该」←「应该」、「只接」←「直接」）时，才输出 T。\n"
    "2. 如果候选片段可能是合法口语、网络新词、热梗、方言、人名/地名/品牌/游戏术语、或跨词正常拼接（如「就事」来自「就事论事」），一律输出 V。\n"
    "3. 宁可漏掉错别字，也绝不误杀合法词或新词。只输出单个字母 T 或 V，不要任何解释。"
)


def build_prompt(bad: str, good: str, sample_ctx: str = "") -> str:
    ctx_part = f"；例句片段：「{sample_ctx}」" if sample_ctx else ""
    return (
        f"<|im_start|>system\n{SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n候选：「{bad}」；同音高频词：「{good}」{ctx_part}\n请判断候选是否为明显错别字（T/V）：<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n</think>\n"
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="JSONL of borderline homophone pairs")
    p.add_argument("--output", required=True, help="JSON dict of verified typos {bad: penalty}")
    p.add_argument("--audit-out", default="", help="Optional JSON audit report sampling TYPO and VALID decisions")
    p.add_argument("--model", default="Qwen/Qwen3.5-35B-A3B")
    p.add_argument("--batch-size", type=int, default=2048)
    p.add_argument("--max-num-seqs", type=int, default=1024)
    p.add_argument("--max-num-batched-tokens", type=int, default=32768)
    p.add_argument("--tp", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=512)
    args = p.parse_args()

    from vllm import LLM, SamplingParams

    items = [json.loads(line) for line in Path(args.input).read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Loaded {len(items):,} borderline homophone pairs for Qwen verification")
    if not items:
        Path(args.output).write_text("{}", encoding="utf-8")
        return

    llm = LLM(
        model=args.model,
        tensor_parallel_size=args.tp,
        max_model_len=args.max_model_len,
        max_num_seqs=args.max_num_seqs,
        max_num_batched_tokens=args.max_num_batched_tokens,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.92,
        trust_remote_code=True,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=2)

    verified: dict[str, float] = {}
    marked_typo: list[dict] = []
    marked_valid: list[dict] = []
    t0 = time.time()
    for start in range(0, len(items), args.batch_size):
        chunk = items[start : start + args.batch_size]
        prompts = [build_prompt(it["bad"], it["good"], it.get("ctx", "")) for it in chunk]
        outputs = llm.generate(prompts, sp, use_tqdm=False)
        for it, out in zip(chunk, outputs):
            ans = out.outputs[0].text.strip().upper()
            if ans.startswith("T"):
                verified[it["bad"]] = float(it["penalty"])
                marked_typo.append({**it, "qwen_ans": ans})
            else:
                marked_valid.append({**it, "qwen_ans": ans})
        done = min(len(items), start + args.batch_size)
        print(f"  [{done:,}/{len(items):,}] verified_typos={len(verified):,} | {done/(time.time()-t0):.1f} pairs/s", flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    Path(args.output).write_text(json.dumps(verified, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {len(verified):,} Qwen-verified typos to {args.output}")

    if args.audit_out:
        import random
        rng = random.Random(42)
        audit = {
            "total_input": len(items),
            "marked_typo": len(marked_typo),
            "marked_valid": len(marked_valid),
            "sample_typo_top30": sorted(marked_typo, key=lambda x: -x.get("bad_count", 0))[:30],
            "sample_typo_random30": rng.sample(marked_typo, min(30, len(marked_typo))),
            "sample_valid_top30": sorted(marked_valid, key=lambda x: -x.get("ratio", 0))[:30],
            "sample_valid_random30": rng.sample(marked_valid, min(30, len(marked_valid))),
        }
        Path(args.audit_out).write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Saved Qwen audit samples to {args.audit_out}")


if __name__ == "__main__":
    main()
