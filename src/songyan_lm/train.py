"""Fast, GPU-efficient training script for SongyanLM (v1 INT8 & v3 Native QAT-INT4 + Conv1d + QK-Norm + MTP-2)."""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from .config import ModelConfig
from .data import iter_mixed_corpus
from .eval_ime import evaluate_ime
from .export import export_sylm
from .model import SongyanLM
from .tokenizer import BOS_ID, SongyanTokenizer


_WORKER_TOK: SongyanTokenizer | None = None


def _init_tok_worker(tok_path: str) -> None:
    global _WORKER_TOK
    _WORKER_TOK = SongyanTokenizer.load(tok_path)


def _encode_doc_batch(docs: list[str]) -> tuple[np.ndarray, int]:
    assert _WORKER_TOK is not None
    tok = _WORKER_TOK
    chunks: list[int] = []
    used = 0
    for doc in docs:
        ids = tok.encode(doc, add_bos=True, add_eos=True)
        if len(ids) >= 8:
            chunks.extend(ids)
            used += 1
    return np.asarray(chunks, dtype=np.uint16), used


def _iter_batches(stream, batch_size: int = 512):
    buf: list[str] = []
    for doc in stream:
        buf.append(doc)
        if len(buf) >= batch_size:
            yield buf
            buf = []
    if buf:
        yield buf


def build_tokenizer_and_corpus(
    out_dir: Path,
    vocab_size: int,
    target_tokens: int,
    tok_sample_docs: int = 25_000,
    seed: int = 42,
    reuse_dir: Path | None = None,
    num_workers: int | None = None,
    eval_blocklist_path: str | None = None,
) -> tuple[SongyanTokenizer, np.ndarray]:
    src_dir = reuse_dir if (reuse_dir and (reuse_dir / "tokenizer.json").exists() and (reuse_dir / "train_tokens.npy").exists()) else out_dir
    tok_path = src_dir / "tokenizer.json"
    buf_path = src_dir / "train_tokens.npy"

    if tok_path.exists() and buf_path.exists():
        print(f"[data] Reusing cached tokenizer and token buffer from {src_dir}.", flush=True)
        tok = SongyanTokenizer.load(tok_path)
        if src_dir != out_dir:
            tok.save(out_dir / "tokenizer.json")
        return tok, np.load(buf_path, mmap_mode="r")

    t0 = time.time()
    workers = min(8, max(1, (os.cpu_count() or 1) if num_workers is None else num_workers))
    print(f"[data] Collecting up to {target_tokens/1e6:.1f}M fresh CN + colloquial + CSW tokens (workers={workers})...", flush=True)
    # Fork tokenizer pool BEFORE starting producer threads or allocating the 3 GB token buffer,
    # avoiding fork-with-threads deadlocks and COW memory bloat.
    saved_tok_path = out_dir / "tokenizer.json"
    sample_docs: list[str] = []
    if tok_path.exists():
        tokenizer = SongyanTokenizer.load(tok_path)
        if tok_path != saved_tok_path:
            tokenizer.save(saved_tok_path)
        ctx = mp.get_context("fork") if (workers > 1 and os.name == "posix") else mp
        pool = ctx.Pool(processes=workers, initializer=_init_tok_worker, initargs=(str(saved_tok_path),)) if workers > 1 else None
        stream = iter_mixed_corpus(max_docs_per_source=2_500_000, seed=seed, eval_blocklist_path=eval_blocklist_path)
    else:
        stream = iter_mixed_corpus(max_docs_per_source=2_500_000, seed=seed, eval_blocklist_path=eval_blocklist_path)
        for doc in stream:
            sample_docs.append(doc)
            if len(sample_docs) >= tok_sample_docs:
                break
        tokenizer = SongyanTokenizer.train_from_texts(
            sample_docs, vocab_size=vocab_size, target_ascii_tokens=2200
        )
        tokenizer.save(saved_tok_path)
        print(
            f"[tok] Built tokenizer (vocab={tokenizer.vocab_size}) from {len(sample_docs)} docs in {time.time()-t0:.1f}s",
            flush=True,
        )
        # Use spawn when producer threads are already running to stay fork-safe.
        ctx = mp.get_context("spawn") if workers > 1 else mp
        pool = ctx.Pool(processes=workers, initializer=_init_tok_worker, initargs=(str(saved_tok_path),)) if workers > 1 else None

    tokens = np.empty(target_tokens, dtype=np.uint16)
    pos = 0
    doc_count = 0
    next_log = 25_000

    def push_arr(arr: np.ndarray, used: int) -> bool:
        nonlocal pos, doc_count, next_log
        if len(arr) > 0:
            n = min(len(arr), target_tokens - pos)
            tokens[pos : pos + n] = arr[:n]
            pos += n
        doc_count += used
        if doc_count >= next_log:
            print(
                f"[data] tokenized {doc_count:,} docs -> {pos/1e6:.1f}M / {target_tokens/1e6:.1f}M tokens ({time.time()-t0:.0f}s)",
                flush=True,
            )
            while next_log <= doc_count:
                next_log += 25_000
        return pos < target_tokens

    def chained_docs():
        yield from sample_docs
        yield from stream

    if pool is None:
        _init_tok_worker(str(saved_tok_path))
        for batch in _iter_batches(chained_docs(), batch_size=1024):
            arr, used = _encode_doc_batch(batch)
            if not push_arr(arr, used):
                break
    else:
        try:
            for arr, used in pool.imap_unordered(_encode_doc_batch, _iter_batches(chained_docs(), batch_size=1024), chunksize=1):
                if not push_arr(arr, used):
                    break
        finally:
            pool.terminate()
            pool.join()

    tokens = tokens[:pos]
    np.save(out_dir / "train_tokens.npy", tokens)
    print(f"[data] Ready: {len(tokens)/1e6:.2f}M tokens from {doc_count:,} docs in {time.time()-t0:.1f}s", flush=True)
    return tokenizer, tokens


def train(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    reuse_dir = Path(args.reuse_data_dir) if args.reuse_data_dir else None

    if torch.cuda.is_available():
        device = torch.device("cuda")
        xm = None
    else:
        try:
            import torch_xla.core.xla_model as _xm  # type: ignore

            device = _xm.xla_device()
            xm = _xm
        except Exception:
            device = torch.device("cpu")
            xm = None

    is_xla = xm is not None
    use_bf16 = is_xla or (device.type == "cuda" and torch.cuda.is_bf16_supported())
    dtype = torch.bfloat16 if use_bf16 else (torch.float16 if device.type == "cuda" else torch.float32)
    amp_device = "xla" if is_xla else device.type
    amp_enabled = is_xla or (device.type == "cuda")

    cfg = ModelConfig(
        vocab_size=args.vocab_size,
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        n_kv_heads=args.n_kv_heads,
        d_ff=args.d_ff,
        max_seq_len=args.seq_len,
        use_conv1d=args.use_conv1d,
        use_qk_norm=args.use_qk_norm,
        use_qat_int4=args.use_qat_int4,
        use_mtp=args.use_mtp,
        use_value_residual=args.use_value_residual,
    )
    cfg.save(out_dir / "config.json")
    print(
        f"[train] device={device} dtype={dtype} params={cfg.param_count_estimate():,} "
        f"qat_int4={cfg.use_qat_int4} prog_qat={args.progressive_qat_ratio} "
        f"conv1d={cfg.use_conv1d} qk_norm={cfg.use_qk_norm} vres={cfg.use_value_residual} mtp={cfg.use_mtp}",
        flush=True,
    )

    tokenizer, token_arr = build_tokenizer_and_corpus(
        out_dir,
        vocab_size=cfg.vocab_size,
        target_tokens=args.target_tokens,
        tok_sample_docs=args.tok_docs,
        seed=args.seed,
        reuse_dir=reuse_dir,
        eval_blocklist_path=args.eval_blocklist or None,
    )
    n_toks = len(token_arr)

    # Optional dedicated held-out validation buffer & final-phase colloquial cooldown buffer
    val_arr = None
    val_path = Path(args.val_tokens_path) if args.val_tokens_path else (reuse_dir / "val_tokens.npy" if reuse_dir else None)
    if val_path and val_path.is_file():
        val_arr = np.load(val_path, mmap_mode="r")
        train_end = n_toks
        print(f"[data] Loaded dedicated validation buffer: {len(val_arr)/1e6:.2f}M tokens from {val_path}", flush=True)
    else:
        val_tokens = min(512_000, n_toks // 20)
        train_end = n_toks - val_tokens
    max_start = train_end - cfg.max_seq_len - 2
    assert max_start > 1024, f"Not enough tokens collected: {n_toks}"

    cool_arr = None
    cool_max_start = 0
    cool_start_step = args.steps + 1
    cool_path = Path(args.cooldown_tokens_path) if args.cooldown_tokens_path else (reuse_dir / "cooldown_tokens.npy" if reuse_dir else None)
    if cool_path and cool_path.is_file() and args.cooldown_ratio > 0.0:
        cool_arr = np.load(cool_path, mmap_mode="r")
        cool_max_start = len(cool_arr) - cfg.max_seq_len - 2
        if cool_max_start > 1024:
            cool_start_step = max(1, int(round(args.steps * (1.0 - args.cooldown_ratio))) + 1)
            print(
                f"[data] Colloquial cooldown enabled: {len(cool_arr)/1e6:.2f}M tokens from {cool_path} "
                f"(active steps {cool_start_step}..{args.steps})",
                flush=True,
            )
        else:
            cool_arr = None

    model = SongyanLM(cfg).to(device)
    # Progressive QAT: train first `progressive_qat_ratio` in clean BF16, then enable INT4 STE
    qat_start_step = int(args.steps * args.progressive_qat_ratio) if (cfg.use_qat_int4 and args.progressive_qat_ratio > 0) else 1
    if cfg.use_qat_int4 and qat_start_step > 1:
        model.set_qat_enabled(False)
        print(f"[train] Progressive QAT: pure BF16 for steps 1..{qat_start_step-1}, INT4 STE from step {qat_start_step}", flush=True)

    def make_compiled(m):
        if device.type == "cuda" and args.compile:
            try:
                return torch.compile(m)
            except Exception as e:
                print(f"[train] torch.compile skipped: {e}", flush=True)
        return m

    model_run = make_compiled(model)

    teacher_run = None
    if args.teacher_ckpt:
        t_ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
        t_cfg = ModelConfig(**t_ckpt["config"])
        assert t_cfg.vocab_size == cfg.vocab_size, f"Teacher vocab {t_cfg.vocab_size} != student {cfg.vocab_size}"
        teacher = SongyanLM(t_cfg).to(device)
        teacher.load_state_dict(t_ckpt["state_dict"], strict=False)
        teacher.eval()
        for param in teacher.parameters():
            param.requires_grad_(False)
        teacher_run = make_compiled(teacher)
        print(
            f"[distill] Loaded frozen Teacher ({t_cfg.param_count_estimate()/1e6:.2f}M) from {args.teacher_ckpt} "
            f"| alpha={args.distill_alpha} T={args.distill_temp}",
            flush=True,
        )

    decay_params = [p for p in model.parameters() if p.dim() >= 2]
    nodecay_params = [p for p in model.parameters() if p.dim() < 2]
    optimizer = torch.optim.AdamW(
        [
            {"params": decay_params, "weight_decay": 0.05},
            {"params": nodecay_params, "weight_decay": 0.0},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
        fused=(device.type == "cuda"),
    )

    def lr_for_step(step: int) -> float:
        warmup = max(150, int(args.steps * 0.04))
        if step < warmup:
            return args.lr * (step + 1) / warmup
        if cool_arr is not None and step >= cool_start_step:
            cool_prog = (step - cool_start_step) / max(1, args.steps - cool_start_step)
            # Smooth low-LR annealing from 0.25*lr down to 0.02*lr over final colloquial cooldown
            return args.lr * (0.02 + 0.23 * 0.5 * (1.0 + math.cos(math.pi * cool_prog)))
        if cool_arr is not None:
            progress = (step - warmup) / max(1, cool_start_step - warmup)
            return args.lr * (0.25 + 0.75 * 0.5 * (1.0 + math.cos(math.pi * progress)))
        progress = (step - warmup) / max(1, args.steps - warmup)
        return args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress)))

    rng = np.random.default_rng(args.seed)
    seq_len = cfg.max_seq_len
    bs = args.batch_size
    grad_accum = max(1, int(args.grad_accum))
    offsets = np.arange(seq_len + 1, dtype=np.int64)[None, :]

    def sample_batch(in_cooldown: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        if in_cooldown and cool_arr is not None:
            starts = rng.integers(0, cool_max_start, size=(bs, 1), dtype=np.int64)
            batch_np = cool_arr[starts + offsets].astype(np.int64)
        else:
            starts = rng.integers(0, max_start, size=(bs, 1), dtype=np.int64)
            batch_np = token_arr[starts + offsets].astype(np.int64)
        trunc_mask = rng.random(bs) < 0.25
        batch_np[trunc_mask, 0] = BOS_ID
        t = torch.from_numpy(batch_np).to(device, non_blocking=True)
        return t[:, :-1].contiguous(), t[:, 1:].contiguous()

    @torch.no_grad()
    def eval_val_ppl(n_batches: int = 16) -> tuple[float, float]:
        model.eval()
        val_rng = np.random.default_rng(9999)
        src_val = val_arr if val_arr is not None else token_arr
        val_lo = 0 if val_arr is not None else train_end
        val_max = len(src_val) - seq_len - 2
        total_ce = torch.zeros((), device=device, dtype=torch.float32)
        for _ in range(n_batches):
            starts = val_rng.integers(val_lo, val_max, size=(bs, 1), dtype=np.int64)
            idx = starts + offsets
            bnp = src_val[idx].astype(np.int64)
            t = torch.from_numpy(bnp).to(device, non_blocking=(device.type == "cuda"))
            with torch.autocast(device_type=amp_device, dtype=dtype, enabled=amp_enabled):
                o = model(t[:, :-1].contiguous(), t[:, 1:].contiguous(), sn_weight=0.0, mtp_weight=0.0)
            total_ce = total_ce + o["ce_loss"].detach().float()
            if is_xla:
                xm.mark_step()
        avg_ce = float(total_ce.item()) / n_batches
        return round(avg_ce, 4), round(math.exp(min(20.0, avg_ce)), 3)

    def cpu_state_dict() -> dict[str, torch.Tensor]:
        if is_xla:
            xm.mark_step()
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}

    start_step = 1
    latest_ckpt = out_dir / "checkpoint_latest.pt"
    if latest_ckpt.is_file():
        saved = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(saved["state_dict"], strict=False)
        if "optimizer" in saved:
            optimizer.load_state_dict(saved["optimizer"])
        start_step = int(saved.get("step", 0)) + 1
        if cfg.use_qat_int4 and start_step >= qat_start_step:
            model.set_qat_enabled(True)
            model_run = make_compiled(model)
        print(f"[train] Resumed from {latest_ckpt} at step {start_step}", flush=True)

    t0 = time.time()
    tokens_seen = 0
    running_ce = torch.zeros((), device=device, dtype=torch.float32)
    running_sn = torch.zeros((), device=device, dtype=torch.float32)
    running_mtp = torch.zeros((), device=device, dtype=torch.float32)

    for step in range(start_step, args.steps + 1):
        if cfg.use_qat_int4 and qat_start_step > 1 and step == qat_start_step:
            print(f"[train] === Step {step}: Enabling Native Group-32 INT4 QAT STE ===", flush=True)
            model.set_qat_enabled(True)
            model_run = make_compiled(model)

        if cool_arr is not None and step == cool_start_step:
            print(f"[train] === Step {step}: Entering Final Colloquial Cooldown Phase ===", flush=True)

        lr = lr_for_step(step)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        in_cool = cool_arr is not None and step >= cool_start_step
        optimizer.zero_grad(set_to_none=True)
        step_ce = torch.zeros((), device=device, dtype=torch.float32)
        step_sn = torch.zeros((), device=device, dtype=torch.float32)
        step_mtp = torch.zeros((), device=device, dtype=torch.float32)
        for _ga in range(grad_accum):
            x, y = sample_batch(in_cooldown=in_cool)
            with torch.autocast(device_type=amp_device, dtype=dtype, enabled=amp_enabled):
                out = model_run(x, y, sn_weight=args.sn_weight, mtp_weight=args.mtp_weight)
                loss = out["loss"]
                if teacher_run is not None and args.distill_alpha > 0.0:
                    with torch.no_grad():
                        t_out = teacher_run(x)
                        t_logits = t_out["logits"]
                    T = max(1e-4, float(args.distill_temp))
                    s_flat = out["logits"].reshape(-1, cfg.vocab_size).float()
                    t_flat = t_logits.reshape(-1, cfg.vocab_size).float()
                    y_flat = y.reshape(-1)
                    mask = y_flat != 0
                    t_probs = F.softmax(t_flat[mask] / T, dim=-1)
                    s_logp = F.log_softmax(s_flat[mask] / T, dim=-1)
                    kd_loss = F.kl_div(s_logp, t_probs, reduction="batchmean") * (T * T)
                    # Blend CE with token-level KD while keeping SN and MTP regularization intact
                    loss = loss + args.distill_alpha * (kd_loss - out["ce_loss"])
                if grad_accum > 1:
                    loss = loss / grad_accum
            loss.backward()
            step_ce = step_ce + out["ce_loss"].detach().float() / grad_accum
            step_sn = step_sn + out["sn_loss"].detach().float() / grad_accum
            if "mtp_loss" in out:
                step_mtp = step_mtp + out["mtp_loss"].detach().float() / grad_accum
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        tokens_seen += bs * grad_accum * seq_len
        running_ce = running_ce + step_ce
        running_sn = running_sn + step_sn
        running_mtp = running_mtp + step_mtp
        if is_xla:
            xm.mark_step()

        if step % args.log_every == 0 or step == 1:
            dt = time.time() - t0
            tps = tokens_seen / max(1e-6, dt)
            denom = 1 if step == 1 else args.log_every
            print(
                f"step {step:5d}/{args.steps} | ce={float(running_ce.item())/denom:.4f} | "
                f"sn={float(running_sn.item())/denom:.4f} | mtp={float(running_mtp.item())/denom:.4f} | "
                f"lr={lr:.2e} | {tps/1000:.1f}k tok/s | {dt:.0f}s",
                flush=True,
            )
            running_ce.zero_()
            running_sn.zero_()
            running_mtp.zero_()

        if args.save_every > 0 and step % args.save_every == 0:
            tmp_ckpt = out_dir / "checkpoint_latest.pt.tmp"
            save_obj = {"step": step, "config": cfg.__dict__, "state_dict": cpu_state_dict()}
            if not is_xla:
                save_obj["optimizer"] = optimizer.state_dict()
            torch.save(save_obj, tmp_ckpt)
            tmp_ckpt.replace(latest_ckpt)
            print(f"[ckpt] Saved {latest_ckpt} at step {step}", flush=True)

        if args.eval_path and (step % args.eval_every == 0 or step == args.steps):
            val_ce, val_ppl = eval_val_ppl()
            if is_xla:
                # Run dynamic-length beam search & candidate scoring on CPU to avoid XLA graph recompilation.
                eval_m = SongyanLM(cfg)
                eval_m.load_state_dict(cpu_state_dict())
                rep = evaluate_ime(eval_m, tokenizer, args.eval_path)
                del eval_m
            else:
                rep = evaluate_ime(model, tokenizer, args.eval_path)
            rep["val_ce"] = val_ce
            rep["val_ppl"] = val_ppl
            print(f"[eval @ step {step}] val_ce={val_ce} val_ppl={val_ppl} | {json.dumps(rep, ensure_ascii=False)}", flush=True)
            (out_dir / f"eval_step_{step}.json").write_text(
                json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            model.train()

    sd_cpu = cpu_state_dict()
    ckpt_path = out_dir / "songyan_lm.pt"
    torch.save({"config": cfg.__dict__, "state_dict": sd_cpu}, ckpt_path)
    if args.no_export_sylm:
        print(f"[done] Saved checkpoint {ckpt_path} (--no-export-sylm set)", flush=True)
        return
    tag = "q4" if cfg.use_qat_int4 else "int8"
    sylm_path = out_dir / f"songyan_lm_{tag}.sylm"
    if is_xla:
        export_m = SongyanLM(cfg)
        export_m.load_state_dict(sd_cpu)
        export_info = export_sylm(export_m, tokenizer, sylm_path)
        del export_m
    else:
        export_info = export_sylm(model, tokenizer, sylm_path)
    print(f"[done] Exported .sylm: {export_info}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=str, default="artifacts/v3")
    p.add_argument("--reuse-data-dir", type=str, default="")
    p.add_argument("--cooldown-tokens-path", type=str, default="")
    p.add_argument("--cooldown-ratio", type=float, default=0.10)
    p.add_argument("--val-tokens-path", type=str, default="")
    p.add_argument("--eval-blocklist", type=str, default="")
    p.add_argument("--eval-path", type=str, default="eval/benchmark_cases.json")
    p.add_argument("--vocab-size", type=int, default=8192)
    p.add_argument("--d-model", type=int, default=384)
    p.add_argument("--n-layers", type=int, default=8)
    p.add_argument("--n-heads", type=int, default=12)
    p.add_argument("--n-kv-heads", type=int, default=2)
    p.add_argument("--d-ff", type=int, default=1024)
    p.add_argument("--seq-len", type=int, default=128)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--lr", type=float, default=1.5e-3)
    p.add_argument("--sn-weight", type=float, default=0.05)
    p.add_argument("--mtp-weight", type=float, default=0.25)
    p.add_argument("--target-tokens", type=int, default=120_000_000)
    p.add_argument("--tok-docs", type=int, default=25_000)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--eval-every", type=int, default=2000)
    p.add_argument("--save-every", type=int, default=2500)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--use-conv1d", action="store_true")
    p.add_argument("--use-qk-norm", action="store_true")
    p.add_argument("--use-qat-int4", action="store_true")
    p.add_argument("--use-mtp", action="store_true")
    p.add_argument("--use-value-residual", action="store_true")
    p.add_argument("--progressive-qat-ratio", type=float, default=0.70)
    p.add_argument("--teacher-ckpt", type=str, default="", help="Optional frozen Teacher .pt checkpoint for Stage-1 token-level KL distillation")
    p.add_argument("--distill-alpha", type=float, default=0.50, help="Blend weight on token-level Teacher KL loss when --teacher-ckpt is set")
    p.add_argument("--distill-temp", type=float, default=1.50, help="Softmax temperature T for token-level Teacher KL distillation")
    p.add_argument("--no-export-sylm", action="store_true")
    p.add_argument("--compile", action="store_true")
    train(p.parse_args())


if __name__ == "__main__":
    main()
