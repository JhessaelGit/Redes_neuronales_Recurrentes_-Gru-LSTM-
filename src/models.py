import torch
import torch.nn as nn


# =========================
#   Atención Clásica (Bahdanau)
# =========================
class Attention(nn.Module):
    def __init__(self, hidden_dim: int):
        super().__init__()
        self.attn = nn.Linear(hidden_dim, 1, bias=False)

    def forward(self, outputs, lengths):
        # outputs: (batch, seq_len, hidden_dim)
        scores = self.attn(outputs).squeeze(-1)  # (batch, seq_len)

        max_len = outputs.size(1)
        mask = torch.arange(max_len, device=lengths.device).unsqueeze(0) >= lengths.unsqueeze(1)
        scores = scores.masked_fill(mask, -1e9)

        attn_weights = torch.softmax(scores, dim=-1)
        context = torch.bmm(attn_weights.unsqueeze(1), outputs).squeeze(1)
        return context, attn_weights



# =========================
#   RNN + Multihead Attention + Embeddings Preentrenados
# =========================
class RNNWithAttention(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embed_dim: int,
        hidden_dim: int,
        num_layers: int,
        num_classes: int,
        rnn_type: str = "lstm",
        bidirectional: bool = False,
        use_attention: bool = True,
        use_mha: bool = True,              # ⭐ NUEVO: usar Multi-Head Attention
        dropout: float = 0.3,
        pretrained_vectors: torch.Tensor = None,   # ⭐ NUEVO: embeddings preentrenados
    ):
        super().__init__()
        self.use_attention = use_attention
        self.use_mha = use_mha
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.hidden_dim = hidden_dim

        # ============================
        #   Embedding (normal o preentrenado)
        # ============================
        if pretrained_vectors is not None:
            self.embedding = nn.Embedding.from_pretrained(
                pretrained_vectors,
                freeze=False,
                padding_idx=0
            )
            embed_dim = pretrained_vectors.size(1)
        else:
            self.embedding = nn.Embedding(
                vocab_size,
                embed_dim,
                padding_idx=0
            )

        self.dropout = nn.Dropout(dropout)

        # ============================
        #   LSTM / GRU
        # ============================
        rnn_cls = nn.LSTM if rnn_type.lower() == "lstm" else nn.GRU

        self.rnn = rnn_cls(
            input_size=embed_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # ============================
        #   Atención Clásica
        # ============================
        attn_input_dim = hidden_dim * self.num_directions
        if use_attention and not use_mha:
            self.attention = Attention(attn_input_dim)

        # ============================
        #   Multihead Attention (Transformer-like)
        # ============================
        if use_mha:
            self.mha = nn.MultiheadAttention(
                embed_dim=attn_input_dim,
                num_heads=4,
                dropout=dropout,
                batch_first=True
            )

        # ============================
        #   Clasificador Final
        # ============================
        self.fc = nn.Sequential(
            nn.Linear(attn_input_dim, attn_input_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(attn_input_dim // 2, num_classes),
        )


    def forward(self, input_ids, lengths):
        # ============================
        #   Embedding
        # ============================
        embedded = self.embedding(input_ids)
        embedded = self.dropout(embedded)

        # ============================
        #   RNN con secuencias variables
        # ============================
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, hidden = self.rnn(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True
        )
        # outputs: (batch, seq_len, hidden_dim * directions)

        # ============================
        #   ATENCIÓN CLÁSICA
        # ============================
        if self.use_attention and not self.use_mha:
            context, attn_weights = self.attention(outputs, lengths)
            logits = self.fc(context)
            return logits

        # ============================
        #   MULTI HEAD ATTENTION
        # ============================
        if self.use_mha:
            # MHA necesita (query, key, value)
            mha_out, attn_weights = self.mha(outputs, outputs, outputs)
            # Pooling global (importante)
            context = mha_out.mean(dim=1)
            logits = self.fc(context)
            return logits

        # ============================
        #   SIN ATENCIÓN → último hidden
        # ============================
        if isinstance(hidden, tuple):
            hidden = hidden[0]

        last_hidden = hidden[-self.num_directions:]
        last_hidden = last_hidden.transpose(0, 1).contiguous().view(
            input_ids.size(0), -1
        )
        logits = self.fc(last_hidden)
        return logits, None
