from tokenizers import Tokenizer
from dataset import Batch, TransformerLoader
from model import Transformer
from transformer import subsequent_mask
import torch
from pathlib import Path

def transformer_lr(step):
    """
    modifies learning rate according to training step
    """
    d_model = 512
    warm_up = 4000
    return min(step**-0.5, (warm_up*step)**-1.5) / d_model**0.5
            

def train_one_epoch(model, loader, optimizer, pad_id, device):
    model.train()

    """
    loader must be a TransformerLoader class(Iterable)
    """
    total_loss = 0
    total_token = 0
    for src, tgt_full in loader:
        src = src.to(device)
        tgt_full = tgt_full.to(device)

        tgt_in = tgt_full[:, :-1]
        labels = tgt_full[:, 1:]

        src_mask = (src != pad_id).unsqueeze(1)
        tgt_pad_mask = (tgt_in != pad_id).unsqueeze(1)
        casual_mask = subsequent_mask(tgt_in.size(1)).to(device)
        tgt_mask = tgt_pad_mask & casual_mask

        log_probs = model(src, tgt_in, src_mask, tgt_mask)
        loss_sum = torch.nn.functional.nll_loss(
    log_probs.transpose(1, 2),
    labels,
    ignore_index=pad_id,
    reduction="sum",
)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer,
            lr_lambda=lambda index: transformer_lr(index+1)
        )
        
        optimizer.zero_grad()
        num_tokens = (labels != pad_id).sum()
        batch_loss = loss_sum/num_tokens
        batch_loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss_sum.item()
        total_token += num_tokens.item()
        

    return total_loss/total_token





