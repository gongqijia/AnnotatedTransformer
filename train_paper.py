"""Prepare WMT14 token IDs and train a Transformer with the paper's base settings."""

import argparse
import json
import math
import os
from contextlib import nullcontext
from itertools import chain, islice
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.distributed as dist
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.nn.parallel import DistributedDataParallel
from torch.nn.utils.rnn import pad_sequence

from dataset import encode_parquet_files
from main_train import transformer_lr
from model import Transformer
from transformer import subsequent_mask


MODEL_DIM = 512
WARMUP_STEPS = 4_000
LABEL_SMOOTHING = 0.1
TOKEN_BUDGET = 25_000
MAX_LENGTH = 256
TOKEN_DTYPE = np.dtype("<u2")


def prepare(args):
    if args.encoded_dir.is_dir():
        metadata = json.loads((args.encoded_dir / "metadata.json").read_text())
        if metadata["tokenizer_sha256"] != tokenizer_digest(args.tokenizer):
            raise ValueError("The encoded corpus was prepared with a different tokenizer")
        if metadata["max_length"] != args.max_length:
            raise ValueError("The encoded corpus was prepared with a different length limit")
        print(f"Encoded corpus already available: {metadata}", flush=True)
        return

    tok = Tokenizer.from_file(str(args.tokenizer))
    if tok.get_vocab_size() > np.iinfo(TOKEN_DTYPE).max + 1:
        raise ValueError("Token IDs do not fit in uint16")
    shards = sorted(args.train_dir.glob("train*.parquet"))
    if not shards:
        raise ValueError(f"No training shards in {args.train_dir}")
    source_rows = sum(pq.ParquetFile(path).metadata.num_rows for path in shards)
    offsets = np.zeros((source_rows + 1, 2), dtype=np.int64)
    kept = seen = 0
    args.encoded_dir.parent.mkdir(parents=True, exist_ok=True)
    records = iter(encode_parquet_files(args.train_dir, args.encoded_dir, tok, train_only=True))
    with TemporaryDirectory(dir=args.encoded_dir.parent) as temporary:
        staging = Path(temporary) / "encoded"
        staging.mkdir()
        with (staging / "src.bin").open("wb") as src, (staging / "tgt.bin").open("wb") as tgt:
            while block := list(islice(records, 4096)):
                seen += len(block)
                pairs = [
                    (record["src_ids"], record["tgt_ids"])
                    for record in block
                    if 0 < record["src_len"] and 1 < record["tgt_len"]
                    and record["max_len"] <= args.max_length
                ]
                if not pairs:
                    continue
                lengths = np.asarray([(len(a), len(b)) for a, b in pairs], dtype=np.int64)
                offsets[kept + 1:kept + len(pairs) + 1] = offsets[kept] + lengths.cumsum(axis=0)
                np.fromiter(chain.from_iterable(a for a, _ in pairs), dtype=TOKEN_DTYPE).tofile(src)
                np.fromiter(chain.from_iterable(b for _, b in pairs), dtype=TOKEN_DTYPE).tofile(tgt)
                kept += len(pairs)
                if seen % (4096 * 64) == 0:
                    print(f"Encoding: examined {seen:,}, kept {kept:,} pairs", flush=True)
        if kept == 0:
            raise ValueError("No usable training pairs")
        np.save(staging / "offsets.npy", offsets[:kept + 1])
        metadata = {
            "source_rows": source_rows, "encoded_pairs": kept,
            "max_length": args.max_length, "vocab_size": tok.get_vocab_size(),
            "pad_id": tok.token_to_id("<pad>"), "tokenizer_sha256": tokenizer_digest(args.tokenizer),
        }
        (staging / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staging.rename(args.encoded_dir)
    print(f"Encoded corpus ready: {metadata}", flush=True)


def tokenizer_digest(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


class EncodedCorpus:
    def __init__(self, directory):
        self.offsets = np.load(directory / "offsets.npy", mmap_mode="r")
        self.lengths = np.diff(self.offsets, axis=0)
        self.src = np.memmap(directory / "src.bin", dtype=TOKEN_DTYPE, mode="r")
        self.tgt = np.memmap(directory / "tgt.bin", dtype=TOKEN_DTYPE, mode="r")

    def batches(self, seed, budget):
        rng = np.random.default_rng(seed)
        indices = rng.permutation(len(self.lengths))
        for start in range(0, len(indices), 20_000):
            pool = indices[start:start + 20_000]
            order = pool[np.argsort(self.lengths[pool].max(axis=1), kind="stable")]
            prefix = np.vstack((np.zeros((1, 2), dtype=np.int64), self.lengths[order].cumsum(axis=0)))
            batches = []
            cursor = 0
            while cursor < len(order):
                end = min(
                    np.searchsorted(prefix[:, side], prefix[cursor, side] + budget, side="right") - 1
                    for side in range(2)
                )
                end = max(cursor + 1, end)
                batches.append(order[cursor:end])
                cursor = end
            for index in rng.permutation(len(batches)):
                yield batches[index]

    def microbatches(self, indices, budget):
        start = 0
        max_length = 0
        for end, length in enumerate(self.lengths[indices].max(axis=1)):
            next_max = max(max_length, int(length))
            if end > start and (end - start + 1) * next_max > budget:
                yield indices[start:end]
                start, next_max = end, int(length)
            max_length = next_max
        yield indices[start:]

    def tensors(self, indices, pad_id, device):
        rows = []
        for side, values in enumerate((self.src, self.tgt)):
            sequences = [
                torch.from_numpy(values[self.offsets[i, side]:self.offsets[i + 1, side]].astype(np.int64))
                for i in indices
            ]
            rows.append(pad_sequence(sequences, batch_first=True, padding_value=pad_id).to(device))
        return rows


def base_model(vocab_size):
    model = Transformer(d_model=MODEL_DIM, vocab_src=vocab_size, vocab_tgt=vocab_size, dropout=0.1)
    model.src_embed.drop_out.p = model.tgt_embed.drop_out.p = 0.1
    model.tgt_embed.Embeddings.lut.weight = model.src_embed.Embeddings.lut.weight
    model.generator.proj.weight = model.src_embed.Embeddings.lut.weight
    # The constructor deep-copies these prototypes into the actual layers.
    for prototype in (model.self_attn, model.src_attn, model.feed_forward):
        prototype.requires_grad_(False)
    for parameter in model.parameters():
        if parameter.requires_grad and parameter.ndim > 1:
            torch.nn.init.xavier_uniform_(parameter)
    return model


def smoothed_loss(model, src, target, pad_id):
    tgt, labels = target[:, :-1], target[:, 1:]
    src_mask = src.ne(pad_id).unsqueeze(1)
    valid = labels.ne(pad_id)
    tgt_mask = tgt.ne(pad_id).unsqueeze(1) & subsequent_mask(tgt.size(1)).to(tgt.device)
    log_probs = model(src, tgt, src_mask, tgt_mask)
    nll = F.nll_loss(log_probs.transpose(1, 2), labels, ignore_index=pad_id, reduction="sum")
    other = ((-log_probs.sum(dim=-1) * valid).sum() - nll) / (log_probs.size(-1) - 1)
    return (1 - LABEL_SMOOTHING) * nll + LABEL_SMOOTHING * other, nll


def save_checkpoint(path, model, optimizer, scheduler, step, epoch, next_batch):
    temporary = path.with_suffix(".partial")
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(), "step": step, "epoch": epoch, "next_batch": next_batch,
    }, temporary)
    temporary.replace(path)


def train(args):
    args.run_dir.mkdir(parents=True, exist_ok=True)
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    device = torch.device("cuda", local_rank) if torch.cuda.is_available() else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl" if device.type == "cuda" else "gloo")

    metadata = json.loads((args.encoded_dir / "metadata.json").read_text())
    pad_id = metadata["pad_id"]
    if pad_id is None:
        raise ValueError("The tokenizer must define <pad>")
    corpus = EncodedCorpus(args.encoded_dir)
    torch.manual_seed(args.seed)
    raw_model = base_model(metadata["vocab_size"]).to(device)
    model = DistributedDataParallel(
        raw_model, device_ids=[local_rank] if device.type == "cuda" else None,
        broadcast_buffers=False, gradient_as_bucket_view=True,
    ) if world > 1 else raw_model
    optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                 lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda index: transformer_lr(index + 1, MODEL_DIM, WARMUP_STEPS)
    )
    checkpoint = args.run_dir / "latest.pt"
    step = epoch = next_batch = 0
    if checkpoint.exists():
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        raw_model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        step, epoch, next_batch = saved["step"], saved["epoch"], saved["next_batch"]
        del saved

    config = {
        **metadata, "steps": args.steps, "global_token_budget_per_side": args.token_budget,
        "microbatch_token_budget_per_side": args.microbatch_tokens, "gpus": world if device.type == "cuda" else 0,
        "d_model": MODEL_DIM, "d_ff": 2048, "layers_per_stack": 6, "heads": 8,
        "dropout": 0.1, "label_smoothing": LABEL_SMOOTHING, "warmup_steps": WARMUP_STEPS,
        "adam_betas": [0.9, 0.98], "adam_epsilon": 1e-9, "seed": args.seed,
    }
    context = nullcontext()
    if rank == 0:
        print(f"Full training ready on {device}, world_size={world}, starting step={step + 1}: {config}", flush=True)
        if args.wandb_project:
            import wandb

            context = wandb.init(project=args.wandb_project, name=args.run_dir.name, config=config)

    with context as run:
        while step < args.steps:
            for batch_index, indices in enumerate(corpus.batches(args.seed + epoch, args.token_budget)):
                if batch_index < next_batch:
                    continue
                if device.type == "cuda":
                    torch.cuda.manual_seed(args.seed + step * world + rank)
                src_tokens, tgt_tokens = map(int, corpus.lengths[indices].sum(axis=0))
                valid_tokens = tgt_tokens - len(indices)
                pieces = list(corpus.microbatches(indices, args.microbatch_tokens))
                rounds = math.ceil(len(pieces) / world)
                optimizer.zero_grad(set_to_none=True)
                totals = torch.zeros(2, device=device)
                for round_index in range(rounds):
                    piece_index = round_index * world + rank
                    active = piece_index < len(pieces)
                    src, tgt = corpus.tensors(pieces[piece_index] if active else indices[:1], pad_id, device)
                    sync = model.no_sync() if world > 1 and round_index < rounds - 1 else nullcontext()
                    with sync:
                        loss, nll = smoothed_loss(model, src, tgt, pad_id)
                        (loss * (world / valid_tokens if active else 0)).backward()
                    if active:
                        totals += torch.stack((loss.detach(), nll.detach()))
                lr = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
                step += 1

                if step <= 3 or step % args.log_every == 0 or step == args.steps:
                    if world > 1:
                        dist.all_reduce(totals)
                    loss_value, nll_value = (totals / valid_tokens).tolist()
                    if not math.isfinite(loss_value):
                        raise RuntimeError(f"Non-finite training loss at step {step}")
                    if rank == 0:
                        print(f"step {step}/{args.steps} | loss {loss_value:.4f} | nll {nll_value:.4f} "
                              f"| pairs {len(indices)} | src_tokens {src_tokens} | tgt_tokens {tgt_tokens} "
                              f"| lr {lr:.7g}", flush=True)
                        if run is not None:
                            run.log({"train_loss": loss_value, "train_nll": nll_value, "learning_rate": lr,
                                     "source_tokens": src_tokens, "target_tokens": tgt_tokens}, step=step)

                if step == 1 or step % args.checkpoint_every == 0 or step == args.steps:
                    if rank == 0:
                        save_checkpoint(checkpoint, raw_model, optimizer, scheduler, step, epoch, batch_index + 1)
                        print(f"Checkpoint saved at step {step}: {checkpoint}", flush=True)
                    if world > 1:
                        dist.barrier()
                if step == args.steps:
                    break
            epoch += 1
            next_batch = 0

        if rank == 0:
            final_weights = args.run_dir / "model.pt"
            temporary = final_weights.with_suffix(".partial")
            torch.save(raw_model.state_dict(), temporary)
            temporary.replace(final_weights)
            print(f"Training complete at step {step}: {final_weights}", flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    prep = mode.add_parser("prepare")
    prep.add_argument("--train-dir", type=Path, required=True)
    prep.add_argument("--tokenizer", type=Path, required=True)
    prep.add_argument("--encoded-dir", type=Path, required=True)
    prep.add_argument("--max-length", type=int, default=MAX_LENGTH)
    fit = mode.add_parser("train")
    fit.add_argument("--encoded-dir", type=Path, required=True)
    fit.add_argument("--run-dir", type=Path, required=True)
    fit.add_argument("--steps", type=int, default=100_000)
    fit.add_argument("--token-budget", type=int, default=TOKEN_BUDGET)
    fit.add_argument("--microbatch-tokens", type=int, default=2048)
    fit.add_argument("--checkpoint-every", type=int, default=500)
    fit.add_argument("--log-every", type=int, default=50)
    fit.add_argument("--seed", type=int, default=42)
    fit.add_argument("--wandb-project")
    config = parser.parse_args()
    (prepare if config.mode == "prepare" else train)(config)
