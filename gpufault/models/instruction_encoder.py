"""Static instruction encoder; no external model downloads or label supervision."""
import torch
from torch import nn
from torch.nn import functional as F


class InstructionEncoder(nn.Module):
    def __init__(self, vocabulary_size, config):
        super().__init__()
        h = config['hidden']
        self.token = nn.Embedding(vocabulary_size, h, padding_idx=0)
        self.position = nn.Embedding(config['max_length'], h)
        layer = nn.TransformerEncoderLayer(h, config['heads'], config['ffn'],
                                           config['dropout'], batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, config['layers'], enable_nested_tensor=False)
        self.output = nn.Linear(h, config['dimension'])
        self.vocabulary = nn.Linear(config['dimension'], vocabulary_size)
        # TransformerEncoder clones a layer; initialize each clone independently.
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            if isinstance(module, nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                nn.init.zeros_(module.in_proj_bias)

    def token_outputs(self, ids):
        mask = ids.eq(0)
        if mask.all(1).any():
            raise ValueError('Empty instruction')
        h = self.token(ids) + self.position(torch.arange(ids.shape[1], device=ids.device))[None]
        return self.output(self.encoder(h, src_key_padding_mask=mask))

    def forward(self, ids):
        valid = ids.ne(0)
        values = self.token_outputs(ids)
        return (values*valid[:, :, None]).sum(1)/valid.sum(1)[:, None]

    def mlm_logits(self, ids):
        return self.vocabulary(self.token_outputs(ids))


def mask_tokens(ids, vocabulary_size, probability=.15):
    """PAD/MASK/UNK are 0/1/2; mask at least one ordinary token per row."""
    ordinary = ids.ge(3)
    if not ordinary.any(1).all():
        raise ValueError('MLM requires an ordinary token in every instruction')
    chosen = (torch.rand(ids.shape, device=ids.device) < probability) & ordinary
    for row in torch.where(~chosen.any(1))[0]:
        choices = torch.where(ordinary[row])[0]
        chosen[row, choices[torch.randint(len(choices), (), device=ids.device)]] = True
    labels = ids.clone().masked_fill(~chosen, -100)
    draw = torch.rand(ids.shape, device=ids.device)
    result = ids.clone()
    result[chosen & (draw < .8)] = 1
    random_positions = chosen & (draw >= .8) & (draw < .9)
    random_ids = torch.randint(3, vocabulary_size, ids.shape, device=ids.device)
    result[random_positions] = random_ids[random_positions]
    return result, labels


def contrastive_loss(first, second, temperature=.1):
    if len(first) < 2 or first.shape != second.shape or temperature <= 0:
        raise ValueError('Contrastive batch requires at least two unique sequences')
    z = F.normalize(torch.cat([first, second]), dim=-1)
    logits = z@z.T/temperature
    logits = logits.masked_fill(torch.eye(len(z), device=z.device, dtype=torch.bool), -torch.inf)
    targets = (torch.arange(len(z), device=z.device)+len(first)) % len(z)
    return F.cross_entropy(logits, targets)
