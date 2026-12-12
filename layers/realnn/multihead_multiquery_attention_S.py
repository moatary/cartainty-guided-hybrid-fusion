import torch
from torch import nn
from torch.nn import Parameter
import torch.nn.functional as F
import sys

# Code adapted from the fairseq repo.

class MultiheadMultiQueryAttention_S(nn.Module):
    """Multi-headed MultiQuery attention.
    """

    def __init__(self, embed_dim, num_heads, attn_dropout=0.,
                 bias=True, add_bias_kv=False, add_zero_attn=False,
                 attnweight_nonlinearity=False, attnweight_nonlinearity_withLSTM=False, weighting_attnweights=False):
        super().__init__()

        self.attnweight_nonlinearity = attnweight_nonlinearity
        self.attnweight_nonlinearity_withLSTM = attnweight_nonlinearity_withLSTM
        self.weighting_attnweights = weighting_attnweights

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.attn_dropout = attn_dropout
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"
        self.scaling = self.head_dim ** -0.5

        self.in_proj_weight = Parameter(torch.Tensor(4 * embed_dim, embed_dim))
        self.register_parameter('in_proj_bias', None)
        if bias:
            self.in_proj_bias = Parameter(torch.Tensor(4 * embed_dim))
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)

        if add_bias_kv:
            self.bias_k = Parameter(torch.Tensor(1, 1, embed_dim))
            self.bias_v = Parameter(torch.Tensor(1, 1, embed_dim))
        else:
            self.bias_k = self.bias_v = None

        self.add_zero_attn = add_zero_attn

        if attnweight_nonlinearity:
            ## learnable nonlinearity
            self.attnweight_nonlinearity = True
            self.learnablenonlinearity_Query1 = Parameter(torch.Tensor(1))
            self.learnablenonlinearity_Query2 = Parameter(torch.Tensor(1))
        else:
            self.query_nonlinearity = False

        self.reset_parameters()
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.in_proj_weight)
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.in_proj_bias is not None:
            nn.init.constant_(self.in_proj_bias, 0.)
            nn.init.constant_(self.out_proj.bias, 0.)
        if self.bias_k is not None:
            nn.init.xavier_normal_(self.bias_k)
        if self.bias_v is not None:
            nn.init.xavier_normal_(self.bias_v)

    def forward(self, query1, query2, key, value, attn_mask=None, WghtsOfAttnWghts=None, QueriesNonlinearities=None):
        """Input shape: Time x Batch x Channel
        Self-attention can be implemented by passing in the same arguments for
        query, key and value. Timesteps can be masked by supplying a T x T mask in the
        `attn_mask` argument. Padding elements can be excluded from
        the key by passing a binary ByteTensor (`key_padding_mask`) with shape:
        batch x src_len, where padding elements are indicated by 1s.
        """
        qkv_same = query1.data_ptr() == query2.data_ptr() == key.data_ptr() == value.data_ptr()
        kv_same = key.data_ptr() == value.data_ptr()

        tgt_len1, bsz1, embed_dim1 = query1.size()
        tgt_len2, bsz2, embed_dim2 = query2.size()
        assert embed_dim1 == embed_dim2 == self.embed_dim
        assert list(query1.size()) == [tgt_len1, bsz1, embed_dim1]
        assert list(query2.size()) == [tgt_len2, bsz2, embed_dim2]
        assert key.size() == value.size()

        aved_state = None

        if qkv_same:
            # self-attention
            raise Exception('not intended for this type of attention mechanism (multiquery)')
            # q, k, v = self.in_proj_qkv(query)
        elif kv_same:
            # encoder-decoder attention
            q1 = self.in_proj_q1(query1)
            q2 = self.in_proj_q2(query2)

            if key is None:
                assert value is None
                k = v = None
            else:
                k, v = self.in_proj_kv(key)
        else:
            q1 = self.in_proj_q1(query1)
            q2 = self.in_proj_q2(query2)
            k = self.in_proj_k(key)
            v = self.in_proj_v(value)
        q1 = q1* self.scaling
        q2 = q2* self.scaling

        if self.bias_k is not None:
            assert self.bias_v is not None
            k = torch.cat([k, self.bias_k.repeat(1, bsz1, 1)])
            v = torch.cat([v, self.bias_v.repeat(1, bsz1, 1)])
            if attn_mask is not None:
                attn_mask = torch.cat([attn_mask, attn_mask.new_zeros(attn_mask.size(0), 1)], dim=1)

        q1 = q1.contiguous().view(tgt_len1, bsz1 * self.num_heads, self.head_dim).transpose(0, 1)
        q2 = q2.contiguous().view(tgt_len2, bsz2 * self.num_heads, self.head_dim).transpose(0, 1)
        if k is not None:
            k = k.contiguous().view(-1, bsz1 * self.num_heads, self.head_dim).transpose(0, 1)
        if v is not None:
            v = v.contiguous().view(-1, bsz1 * self.num_heads, self.head_dim).transpose(0, 1)

        src_len = k.size(1)

        if self.add_zero_attn:
            src_len += 1
            k = torch.cat([k, k.new_zeros((k.size(0), 1) + k.size()[2:])], dim=1)
            v = torch.cat([v, v.new_zeros((v.size(0), 1) + v.size()[2:])], dim=1)
            if attn_mask is not None:
                attn_mask = torch.cat([attn_mask, attn_mask.new_zeros(attn_mask.size(0), 1)], dim=1)

        attn_weights1 = torch.bmm(q1, k.transpose(1, 2))
        attn_weights2 = torch.bmm(q2, k.transpose(1, 2))
        assert list(attn_weights1.size()) == [bsz1 * self.num_heads, tgt_len1, src_len]
        assert list(attn_weights2.size()) == [bsz2 * self.num_heads, tgt_len2, src_len]

        if attn_mask is not None:
            try:
                attn_weights1 += attn_mask.unsqueeze(0)
                attn_weights2 += attn_mask.unsqueeze(0)
            except:
                print(attn_weights1.shape)
                print(attn_weights2.shape)
                print(attn_mask.unsqueeze(0).shape)
                assert False

        attn_weights1 = F.softmax(attn_weights1.float(), dim=-1).type_as(attn_weights1)
        attn_weights2 = F.softmax(attn_weights2.float(), dim=-1).type_as(attn_weights2)

        #   attnweight_nonlinearity
        if self.attnweight_nonlinearity == True:
            if self.attnweight_nonlinearity_withLSTM == False:
                # attn_weights1 = (1e-7+attn_weights1) ** (torch.sigmoid(self.learnablenonlinearity_Query1)) ##TODO: maybe not gradientable and u should use b log a


                attn_weights1 = (1e-7+attn_weights1) ** (1/(1+torch.abs(self.learnablenonlinearity_Query1)))
                attn_weights2 = (1e-7+attn_weights2) ** (1/(1+torch.abs(self.learnablenonlinearity_Query2)))

                # # attn_weights1 = torch.exp( torch.log(1e-7+attn_weights1) * (1/(1+torch.abs(self.learnablenonlinearity_Query1))) )
                # # attn_weights2 = torch.exp( torch.log(1e-7+attn_weights2) * (1/(1+torch.abs(self.learnablenonlinearity_Query2))) )

                # # attn_weights1 = torch.exp( torch.log(1e-7+attn_weights1) * (1/(1+torch.abs(self.learnablenonlinearity_Query1))) )
                # # attn_weights2 = torch.exp( torch.log(1e-7+attn_weights2) * (1-1/(1+torch.abs(self.learnablenonlinearity_Query1))) )

                # # attn_weights1 = attn_weights1 ** (1+torch.abs(self.learnablenonlinearity_Query1))
                # # attn_weights2 = attn_weights2 ** (1+torch.abs(self.learnablenonlinearity_Query2))
            else:
                # #

                # # attn_weights1 = torch.exp( torch.log(1e-7+attn_weights1) * torch.unsqueeze( torch.unsqueeze( torch.kron(torch.ones([self.num_heads]), 1/(1+torch.abs(QueriesNonlinearities[0])) ), dim=1 ), dim=2) )
                # # attn_weights2 = torch.exp( torch.log(1e-7+attn_weights2) * torch.unsqueeze( torch.unsqueeze( torch.kron(torch.ones([self.num_heads]), 1/(1+torch.abs(QueriesNonlinearities[1])) ), dim=1 ), dim=2) )

                # **

                attn_weights1 = (1e-7+attn_weights1) ** torch.unsqueeze( torch.unsqueeze( torch.kron( torch.sigmoid(QueriesNonlinearities[0]), torch.ones([self.num_heads]) ), dim=1 ), dim=2)
                attn_weights2 = (1e-7+attn_weights2) ** torch.unsqueeze( torch.unsqueeze( torch.kron( torch.sigmoid(QueriesNonlinearities[1]), torch.ones([self.num_heads]) ), dim=1 ), dim=2)


        if self.weighting_attnweights == False:
            attn_weights = attn_weights1 * attn_weights2
        else:
            attn_weights = attn_weights1 * attn_weights2 * torch.kron( torch.unsqueeze(WghtsOfAttnWghts, dim=1), torch.ones([self.num_heads, 1, 1])) ##TODO: check it

        ##attn_weights = attn_weights / torch.unsqueeze( torch.sum(attn_weights,dim=-1), dim=2) ##TODO: CHANGE TO THE FOLLWING LINE:

        attn_weights = F.dropout(attn_weights, p=self.attn_dropout, training=self.training)

        attn = torch.bmm(attn_weights, v)
        assert list(attn.size()) == [bsz1 * self.num_heads, tgt_len1, self.head_dim]

        attn = attn.transpose(0, 1).contiguous().view(tgt_len1, bsz1, embed_dim1)
        attn = self.out_proj(attn)

        # average attention weights over heads
        attn_weights = attn_weights.view(bsz1, self.num_heads, tgt_len1, src_len)
        attn_weights = attn_weights.sum(dim=1) / self.num_heads
        return attn, attn_weights

    def in_proj_qkv(self, query):
        return self._in_proj(query).chunk(3, dim=-1)

    def in_proj_kv(self, key):
        return self._in_proj(key, start=self.embed_dim).chunk(2, dim=-1)

    def in_proj_q1(self, query, **kwargs):
        return self._in_proj(query, end=self.embed_dim, **kwargs)

    def in_proj_q2(self, query, **kwargs):
        return self._in_proj(query, start=self.embed_dim, end=2*self.embed_dim, **kwargs)

    def in_proj_k(self, key):
        return self._in_proj(key, start=2*self.embed_dim, end=3 * self.embed_dim)

    def in_proj_v(self, value):
        return self._in_proj(value, start=3 * self.embed_dim)

    def _in_proj(self, input, start=0, end=None, **kwargs):
        weight = kwargs.get('weight', self.in_proj_weight)
        bias = kwargs.get('bias', self.in_proj_bias)
        weight = weight[start:end, :]
        if bias is not None:
            bias = bias[start:end]
        return F.linear(input, weight, bias)
