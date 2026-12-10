import torch

from transformer import subsequent_mask

def train_one_epoch(model, loader, optimizer, pad_id, scheduler, device):
    """Train on each batch and return the mean loss per valid target token."""
    model.train()
    total_loss = 0.0
    total_tokens = 0
    for src, tgt_full in loader:
        src = src.to(device)
        tgt_full = tgt_full.to(device)

        tgt_in = tgt_full[:, :-1]
        labels = tgt_full[:, 1:]
        num_tokens = (labels != pad_id).sum().item()
        if num_tokens == 0:
            continue

        src_mask = (src != pad_id).unsqueeze(1)
        tgt_pad_mask = (tgt_in != pad_id).unsqueeze(1)
        causal_mask = subsequent_mask(tgt_in.size(1)).to(device)
        tgt_mask = tgt_pad_mask & causal_mask

        optimizer.zero_grad()
        log_probs = model(src, tgt_in, src_mask, tgt_mask)
        loss_sum = torch.nn.functional.nll_loss(
            log_probs.transpose(1, 2), labels, ignore_index=pad_id, reduction="sum"
        )
        batch_loss = loss_sum / num_tokens
        batch_loss.backward()
        optimizer.step()
        scheduler.step()
        total_loss += loss_sum.item()
        total_tokens += num_tokens

    if total_tokens == 0:
        raise ValueError("The training loader yielded no valid target tokens")
    return total_loss / total_tokens





