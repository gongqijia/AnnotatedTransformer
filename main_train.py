import argparse
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter

import torch

from tokenizers import Tokenizer
from dataset import Batch, TransformerLoader
from model import Transformer
from engine import train_one_epoch

def get_device():
    """Get the available device (GPU if available, else CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def transformer_lr(step, d_model=512, warmup_steps=4000):
    """Compute the Transformer learning rate for a one-based update step."""
    return d_model ** -0.5 * min(step ** -0.5, step * warmup_steps ** -1.5)

def main(hparams):
    if hparams.epochs < 1:
        raise ValueError("epochs must be positive")

    tok = Tokenizer.from_file(str(hparams.tokenizer_path))
    pad_id = tok.token_to_id("<pad>")
    if pad_id is None:
        raise ValueError("The tokenizer must define a <pad> token")

    batch = Batch(
        hparams.train_dir,
        hparams.tokenizer_path.parent,
        hparams.buffer_size,
        hparams.batch_size,
        tok=tok,
        train_only=True,
    )
    train_loader = TransformerLoader(batch, pad_id=pad_id)
    vocab_size = tok.get_vocab_size()
    device = get_device()
    d_model = 512
    warmup_steps = 4000

    model = Transformer(d_model=d_model, vocab_src=vocab_size, vocab_tgt=vocab_size).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda index: transformer_lr(index + 1, d_model, warmup_steps),
    )

    run_context = nullcontext()
    wandb_project = getattr(hparams, "wandb_project", None)
    if wandb_project:
        import wandb

        run_context = wandb.init(
            project=wandb_project,
            config={
                "epochs": hparams.epochs,
                "batch_size": hparams.batch_size,
                "buffer_size": hparams.buffer_size,
                "d_model": d_model,
                "vocab_size": vocab_size,
                "warmup_steps": warmup_steps,
            },
        )

    with run_context as run:
        for epoch in range(1, hparams.epochs + 1):
            start = perf_counter()
            loss = train_one_epoch(model, train_loader, optimizer, pad_id, scheduler, device)
            elapsed = perf_counter() - start
            print(f"Epoch {epoch}/{hparams.epochs} | loss: {loss:.4f} | {elapsed:.1f}s", flush=True)
            if run is not None:
                run.log(
                    {
                        "train_loss": loss,
                        "next_lr": scheduler.get_last_lr()[0],
                        "epoch_seconds": elapsed,
                    },
                    step=epoch,
                )

        if hparams.save_path is not None:
            hparams.save_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), hparams.save_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_dir", type=Path, required=True)
    parser.add_argument("--tokenizer_path", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--buffer_size", type=int, required=True)
    parser.add_argument("--batch_size", type=int, required=True)
    parser.add_argument("--save_path", type=Path)
    parser.add_argument("--wandb-project", help="Enable W&B logging to this project")
    main(parser.parse_args())
