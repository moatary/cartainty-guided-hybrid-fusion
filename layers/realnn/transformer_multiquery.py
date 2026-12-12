import torch
from torch import nn
import torch.nn.functional as F
from .position_embedding import SinusoidalPositionalEmbedding
from .multihead_attention import MultiheadAttention
from .multihead_multiquery_attention import MultiheadMultiQueryAttention
from .multihead_multiquery_attention_S import MultiheadMultiQueryAttention_S
import math


class TransformerEncoderMultiQuery(nn.Module):
    """
    Transformer encoder consisting of *args.encoder_layers* layers. Each layer
    is a :class:`TransformerEncoderLayer`.
    Args:
        embed_tokens (torch.nn.Embedding): input embedding
        num_heads (int): number of heads
        layers (int): number of layers
        attn_dropout (float): dropout applied on the attention weights
        relu_dropout (float): dropout applied on the first layer of the residual block
        res_dropout (float): dropout applied on the residual block
        attn_mask (bool): whether to apply mask on the attention weights
    """

    def __init__(self, embed_dim, num_heads, layers, attn_dropout=0.0, relu_dropout=0.0, res_dropout=0.0,
                 embed_dropout=0.0, attn_mask=False,special_attention_mechanism='MultiQuery'):
        super().__init__()
        self.dropout = embed_dropout      # Embedding dropout
        self.attn_dropout = attn_dropout
        self.embed_dim = embed_dim
        self.embed_scale = math.sqrt(embed_dim)
        self.embed_positions = SinusoidalPositionalEmbedding(embed_dim)

        self.attn_mask = attn_mask

        self.layers = nn.ModuleList([])
        for layer in range(layers):
            new_layer = TransformerEncoderLayerMultiQuery(embed_dim,
                                                num_heads=num_heads,
                                                attn_dropout=attn_dropout,
                                                relu_dropout=relu_dropout,
                                                res_dropout=res_dropout,
                                                attn_mask=attn_mask,
                                                special_attention_mechanism=special_attention_mechanism)
            self.layers.append(new_layer)

        self.register_buffer('version', torch.Tensor([2]))
        self.normalize = True
        if self.normalize:
            self.layer_norm = LayerNorm(embed_dim)

    def forward(self, x_in1, x_in2, x_in_k = None, x_in_v = None, WghtsOfAttnWghts=None, QueriesNonlinearities=None):
        """
        Args:
            x_in1 (FloatTensor): embedded input of shape `(src_len, batch, embed_dim)`
            x_in2 (FloatTensor): embedded input of shape `(src_len, batch, embed_dim)`
            x_in_k (FloatTensor): embedded input of shape `(src_len, batch, embed_dim)`
            x_in_v (FloatTensor): embedded input of shape `(src_len, batch, embed_dim)`
        Returns:
            dict:
                - **encoder_out** (Tensor): the last encoder layer's output of
                  shape `(src_len, batch, embed_dim)`
                - **encoder_padding_mask** (ByteTensor): the positions of
                  padding elements of shape `(batch, src_len)`
        """
        # embed tokens and positions
        x1 = self.embed_scale * x_in1 ##TODO: WHY??
        if self.embed_positions is not None:
            x1 += self.embed_positions(x_in1.transpose(0, 1)[:, :, 0]).transpose(0, 1)   # Add positional embedding
        x1 = F.dropout(x1, p=self.dropout, training=self.training)

        x2 = self.embed_scale * x_in2 ##TODO: WHY??
        if self.embed_positions is not None:
            x2 += self.embed_positions(x_in2.transpose(0, 1)[:, :, 0]).transpose(0, 1)   # Add positional embedding
        x2 = F.dropout(x2, p=self.dropout, training=self.training)

        if x_in_k is not None and x_in_v is not None:
            # embed tokens and positions
            x_k = self.embed_scale * x_in_k
            x_v = self.embed_scale * x_in_v
            if self.embed_positions is not None:
                x_k += self.embed_positions(x_in_k.transpose(0, 1)[:, :, 0]).transpose(0, 1)   # Add positional embedding
                x_v += self.embed_positions(x_in_v.transpose(0, 1)[:, :, 0]).transpose(0, 1)   # Add positional embedding
            x_k = F.dropout(x_k, p=self.dropout, training=self.training)
            x_v = F.dropout(x_v, p=self.dropout, training=self.training)

        # encoder layers
        intermediates = [x_k]
        for layer in self.layers:
            x_k = layer(x1, x2, x_k, x_k, WghtsOfAttnWghts, QueriesNonlinearities)
            intermediates.append(x_k)

        if self.normalize:
            x_k = self.layer_norm(x_k)

        return x_k

    def max_positions(self):
        """Maximum input length supported by the encoder."""
        if self.embed_positions is None:
            return self.max_source_positions
        return min(self.max_source_positions, self.embed_positions.max_positions())


class TransformerEncoderLayerMultiQuery(nn.Module):
    """Encoder layer block.
    In the original paper each operation (multi-head attention or FFN) is
    postprocessed with: `dropout -> add residual -> layernorm`. In the
    tensor2tensor code they suggest that learning is more robust when
    preprocessing each layer with layernorm and postprocessing with:
    `dropout -> add residual`. We default to the approach in the paper, but the
    tensor2tensor approach can be enabled by setting
    *args.encoder_normalize_before* to ``True``.
    Args:
        embed_dim: Embedding dimension
    """

    def __init__(self, embed_dim, num_heads=4, attn_dropout=0.1, relu_dropout=0.1, res_dropout=0.1,
                 attn_mask=False, special_attention_mechanism='MultiQuery', attnweight_nonlinearity=False):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads

        if special_attention_mechanism == 'MultiQuery':
            self.self_attn = MultiheadMultiQueryAttention(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                attn_dropout=attn_dropout
            )
        elif special_attention_mechanism == 'MultiQuery_S':
            self.self_attn = MultiheadMultiQueryAttention_S(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                attn_dropout=attn_dropout
            )
        elif special_attention_mechanism == 'MultiQuery_S_N':
            self.self_attn = MultiheadMultiQueryAttention_S(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                attn_dropout=attn_dropout,
                attnweight_nonlinearity=True
            )
        elif special_attention_mechanism == 'MultiQuery_S_Nlstm':
            self.self_attn = MultiheadMultiQueryAttention_S(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                attn_dropout=attn_dropout,
                attnweight_nonlinearity=True,
                attnweight_nonlinearity_withLSTM=True
            )
        elif special_attention_mechanism == 'MultiQuery_S_WoW':
            self.self_attn = MultiheadMultiQueryAttention_S(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                attn_dropout=attn_dropout,
                weighting_attnweights=True
            )
        elif special_attention_mechanism == 'MultiQuery_S_N_WoW':
            self.self_attn = MultiheadMultiQueryAttention_S(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                attn_dropout=attn_dropout,
                attnweight_nonlinearity=True,
                weighting_attnweights=True
            )
        elif special_attention_mechanism == 'MultiQuery_S_Nlstm_WoW':
            self.self_attn = MultiheadMultiQueryAttention_S(
                embed_dim=self.embed_dim,
                num_heads=self.num_heads,
                attn_dropout=attn_dropout,
                attnweight_nonlinearity=True,
                attnweight_nonlinearity_withLSTM=True,
                weighting_attnweights=True
            )

        self.attn_mask = attn_mask

        self.relu_dropout = relu_dropout
        self.res_dropout = res_dropout
        self.normalize_before = True

        self.fc1 = Linear(self.embed_dim, 4*self.embed_dim)   # The "Add & Norm" part in the paper
        self.fc2 = Linear(4*self.embed_dim, self.embed_dim)
        self.layer_norms = nn.ModuleList([LayerNorm(self.embed_dim) for _ in range(2)])

    def forward(self, x1, x2, x_k=None, x_v=None, WghtsOfAttnWghts=None, QueriesNonlinearities=None):
        """
        Args:
            x (Tensor): input to the layer of shape `(seq_len, batch, embed_dim)`
            encoder_padding_mask (ByteTensor): binary ByteTensor of shape
                `(batch, src_len)` where padding elements are indicated by ``1``.
            x_k (Tensor): same as x
            x_v (Tensor): same as x
        Returns:
            encoded output of shape `(batch, src_len, embed_dim)`
        """
        residual = x1
        x1 = self.maybe_layer_norm(0, x1, before=True)
        mask = buffered_future_mask(x1, x_k) if self.attn_mask else None
        residual = x2
        x2 = self.maybe_layer_norm(0, x2, before=True)
        mask = buffered_future_mask(x2, x_k) if self.attn_mask else None

        x_k = self.maybe_layer_norm(0, x_k, before=True)
        x_v = self.maybe_layer_norm(0, x_v, before=True)
        x, _ = self.self_attn(query1=x1, query2=x2, key=x_k, value=x_v, attn_mask=mask, WghtsOfAttnWghts=WghtsOfAttnWghts, QueriesNonlinearities=QueriesNonlinearities)

        x = F.dropout(x, p=self.res_dropout, training=self.training)
        x = residual + x
        x = self.maybe_layer_norm(0, x, after=True)

        residual = x
        x = self.maybe_layer_norm(1, x, before=True)
        x = F.relu(self.fc1(x))
        x = F.dropout(x, p=self.relu_dropout, training=self.training)
        x = self.fc2(x)
        x = F.dropout(x, p=self.res_dropout, training=self.training)
        x = residual + x
        x = self.maybe_layer_norm(1, x, after=True)
        return x

    def maybe_layer_norm(self, i, x, before=False, after=False):
        assert before ^ after
        if after ^ self.normalize_before:
            return self.layer_norms[i](x)
        else:
            return x

def fill_with_neg_inf(t):
    """FP16-compatible function that fills a tensor with -inf."""
    return t.float().fill_(float('-inf')).type_as(t)


def buffered_future_mask(tensor, tensor2=None):
    dim1 = dim2 = tensor.size(0)
    if tensor2 is not None:
        dim2 = tensor2.size(0)
    future_mask = torch.triu(fill_with_neg_inf(torch.ones(dim1, dim2)), 1+abs(dim2-dim1))
    if tensor.is_cuda:
        future_mask = future_mask.cuda()
    return future_mask[:dim1, :dim2]


def Linear(in_features, out_features, bias=True):
    m = nn.Linear(in_features, out_features, bias)
    nn.init.xavier_uniform_(m.weight)
    if bias:
        nn.init.constant_(m.bias, 0.)
    return m


def LayerNorm(embedding_dim):
    m = nn.LayerNorm(embedding_dim)
    return m
