from torch import nn
from transformer import MultiHeadedAttention, PositionwiseFeedForward
from transformer import Encoder, EncoderLayer, Decoder, DecoderLayer
from transformer import InputEmbedding
from transformer import Generator


class Transformer(nn.Module):
    """
    A standard Encoder-Decoder architecture. From Annotated Transformer by Harvard NLP lab.
    """
    def __init__(self, d_model, vocab_src, vocab_tgt, h=8, N=6, dropout=0.1):
        super().__init__()
        self.self_attn = MultiHeadedAttention(h, d_model)
        self.src_attn = MultiHeadedAttention(h, d_model)
        self.feed_forward = PositionwiseFeedForward(d_model, 4*d_model) #d_ff is often set to 4*d_model
        self.encoder = Encoder(EncoderLayer(d_model, self.self_attn, self.feed_forward, dropout), N)
        self.decoder = Decoder(DecoderLayer(d_model, self.self_attn, self.src_attn, self.feed_forward, dropout), N)
        self.src_embed = InputEmbedding(vocab_size=vocab_src, d_model=d_model)
        self.tgt_embed = InputEmbedding(vocab_size=vocab_tgt, d_model=d_model)
        self.generator = Generator(d_model, vocab_tgt)

    def encode(self, src, src_mask):
        return self.encoder(self.src_embed(src), src_mask)

    def decode(self, memory, src_mask, tgt, tgt_mask):
        return self.decoder(self.tgt_embed(tgt), memory, src_mask, tgt_mask)

    def forward(self, src, tgt, src_mask, tgt_mask):
        memory = self.encode(src, src_mask)
        return self.generator(self.decode(memory, src_mask, tgt, tgt_mask))
