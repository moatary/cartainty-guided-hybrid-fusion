# -*- coding: utf-8 -*-
"""Wrapper that embeds text (GloVe) and passes the three modalities to the selected fusion network.

Part of: Certainty-guided hybrid fusion for multimodal behavior classification.
"""
import torch
from torch import nn

class _EmbeddingModel(nn.Module):
    def __init__(self, opt, model):
        super(_EmbeddingModel, self).__init__()
        self.model = model(opt)
        if opt.t_embedding_enabled:
            embedding_matrix1 = torch.tensor(opt.t_embedding_obj.lookup_table, dtype=torch.float)
            self.t_embed = nn.Embedding.from_pretrained(embedding_matrix1, freeze= not opt.t_embedding_trainable)

        if opt.v_embedding_enabled:
            embedding_matrix2 = torch.tensor(opt.v_embedding_obj.lookup_table, dtype=torch.float)
            self.v_embed = nn.Embedding.from_pretrained(embedding_matrix2, freeze= not opt.v_embedding_trainable)

        if opt.a_embedding_enabled:
            embedding_matrix3 = torch.tensor(opt.a_embedding_obj.lookup_table, dtype=torch.float)
            self.a_embed = nn.Embedding.from_pretrained(embedding_matrix3, freeze= not opt.a_embedding_trainable)


    def forward(self, in_modalities):
        in_modalities = [self.t_embed(in_modalities[0]) if len(in_modalities[0].shape) == 2 else in_modalities[0],
                         self.v_embed(in_modalities[1]) if len(in_modalities[1].shape) == 2 else in_modalities[1],
                         self.a_embed(in_modalities[2]) if len(in_modalities[2].shape) == 2 else in_modalities[2]]

        return self.model(in_modalities)
