# -*- coding: utf-8 -*-
"""FR (Fig. 1): Feature Reinforcement with data-INDEPENDENT (stand-alone) learnable modality scalers, no extra loss.

Part of: Certainty-guided hybrid fusion for multimodal behavior classification.
"""

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import Parameter

from layers.realnn.transformer import TransformerEncoder
from layers.realnn.transformer_multiquery import TransformerEncoderMultiQuery
from utils.necessary_functions import *


class MULT14_MqCmWN_StandaloneWghtModal_NoMulDcsn(nn.Module):
    def __init__(self, opt):

        super(MULT14_MqCmWN_StandaloneWghtModal_NoMulDcsn, self).__init__()
        self.device = opt.device
        self.input_dims = opt.input_dims
        self.contracted_dim = opt.contracted_dim

        self.output_dim = opt.output_dim


        num_modalities = len(self.input_dims)
        self.num_heads = opt.num_heads
        self.layers = opt.layers

        if type(opt.attn_dropouts) == float:
            self.attn_dropouts = [opt.attn_dropouts]
        else:
            self.attn_dropouts = [float(s) for s in opt.attn_dropouts.split(',')]

        self.self_attn_dropout = opt.self_attn_dropout
        self.relu_dropout = opt.relu_dropout
        self.res_dropout = opt.res_dropout
        self.out_dropout = opt.out_dropout
        self.embed_dropout = opt.embed_dropout
        self.attn_mask = opt.attn_mask

        combined_dim = self.contracted_dim* num_modalities* (num_modalities)

        # 0. Temporal convolutional layers
        self.projs = nn.ModuleList([nn.Conv1d(_dim, self.contracted_dim,  kernel_size=1, \
                                              padding = 0, bias = False) for _dim in self.input_dims])

        # 1. Crossmodal Attentions
        self.cross_modal_trans = nn.ModuleList()
        for i in range(len(self.input_dims)):
            trans_i = nn.ModuleList()
            for j in range(len(self.input_dims)):
                if j == i:
                    trans_i_with_j = self.get_network((num_modalities-1)*self.contracted_dim,self.self_attn_dropout,layers=3)
                else:
                    trans_i_with_j = self.get_network(self.contracted_dim,self.attn_dropouts[j])
                trans_i.append(trans_i_with_j)
            self.cross_modal_trans.append(trans_i)

        # 2. Biquery attention mechanism
        self.cross_modal_trans2 = nn.ModuleList()
        self.trans_i2 = nn.ModuleList()
        for i in range(3):
            trans_i_with_j = self.get_network(self.contracted_dim, self.self_attn_dropout, layers=3)
            self.trans_i2.append(trans_i_with_j)

        for j in range(len(self.input_dims)):
            trans_i_with_j = self.get_network(self.contracted_dim,self.attn_dropouts[j], special_attention_mechanism='MultiQuery_S_Nlstm')#MultiQuery_S_Nlstm_WoW MultiQuery_S_N_WoW MultiQuery_S_Nlstm_WoW MultiQuery_S_N_WoW MultiQuery_S_Nlstm
            self.cross_modal_trans2.append(trans_i_with_j)

        # 3. Projection layers
        self.proj1 = nn.Linear(combined_dim, combined_dim)
        self.proj2 = nn.Linear(combined_dim, combined_dim)
        self.out_layer = nn.Linear(combined_dim, self.output_dim)

        # 4. attention nonlinearity and Weights of attention weights
        from .SimpleNet import SimpleNet
        self.denses = nn.ModuleList()
        for i in range(len(self.input_dims)):
            self.denses.append(SimpleNet(self.input_dims[i], self.contracted_dim, 0.3, 1))

        self.fc_attnweights = nn.Linear(self.contracted_dim,1)
        self.fc_querynonlinearity = nn.ModuleList()
        self.lstms = nn.ModuleList()
        self.bn = nn.ModuleList()
        for i in range(len(self.input_dims)):
            self.fc_querynonlinearity.append(nn.Linear(self.contracted_dim,1))
            self.lstms.append(nn.LSTMCell(self.input_dims[i], self.contracted_dim))
            self.bn.append(nn.BatchNorm1d(self.input_dims[i]))

        # 5. standalone modality prioritization parameters
        self.standalone12av_al_vl_OfL = torch.tensor([[1., 1.], [1., 1.], [1., 1.]], requires_grad=True)
        self.standalone12av_al_vl_OfL = Parameter(self.standalone12av_al_vl_OfL, requires_grad=bool(opt.standalone12av_al_vl_ofl))
        self.standalone13avl_Mq = torch.tensor([1., 1., 1.], requires_grad=True)
        self.standalone13avl_Mq = Parameter(self.standalone13avl_Mq, requires_grad=bool(opt.standalone13avl_mq))

        self.standalone13avl_Cm = torch.tensor([1., 1., 1.], requires_grad=True)
        self.standalone13avl_Cm = Parameter(self.standalone13avl_Cm, requires_grad=bool(opt.standalone13avl_cm))

        self.standalone23AvVlLa_Mq = torch.tensor([1., 1., 1.], requires_grad=True)
        self.standalone23AvVlLa_Mq = Parameter(self.standalone23AvVlLa_Mq, requires_grad=bool(opt.standalone23avvlla_mq))

        self.standalone23AvVlLa_Cm = torch.tensor([1., 1., 1.], requires_grad=True)
        self.standalone23AvVlLa_Cm = Parameter(self.standalone23AvVlLa_Cm, requires_grad=bool(opt.standalone23avvlla_cm))


        if opt.normmodalitypriorit == 'Sigmoid':
            self.NormModality = torch.sigmoid
        elif opt.normmodalitypriorit == 'SoftmaxOverModalities':
            self.NormModality = tsoftmax


    def get_network(self, embed_dim, attn_dropout, layers = -1, special_attention_mechanism=None):
        if special_attention_mechanism is None:
            return TransformerEncoder(embed_dim=embed_dim,
                                      num_heads=self.num_heads,
                                      layers=max(self.layers, layers),
                                      attn_dropout=attn_dropout,
                                      relu_dropout=self.relu_dropout,
                                      res_dropout=self.res_dropout,
                                      embed_dropout=self.embed_dropout,
                                      attn_mask=self.attn_mask   )
        else:
            return TransformerEncoderMultiQuery(embed_dim=embed_dim,
                                                num_heads=self.num_heads,
                                                layers=max(self.layers, layers),
                                                attn_dropout=attn_dropout,
                                                relu_dropout=self.relu_dropout,
                                                res_dropout=self.res_dropout,
                                                embed_dropout=self.embed_dropout,
                                                attn_mask=self.attn_mask,
                                                special_attention_mechanism=special_attention_mechanism)

    def forward(self, in_modalities):

        """
        text, audio, and vision should have dimension [batch_size, seq_len, n_features]
        """

        #                else modality for modality in in_modalities]

        # standalone

        # dense attention for weighting of attention weights
        WghtsOfAttnWghts=[]
        # #### DELETE THIS AND UNCOMMENT WghtsOfAttnWghts UNDER
        # ####
        in_modalities = [p.transpose(1,2) for p in in_modalities] # BS 74 20

        # feed into attention-lstm
        self.h = torch.zeros(in_modalities[0].shape[0], self.contracted_dim).to(self.device)
        self.c = torch.zeros(in_modalities[0].shape[0], self.contracted_dim).to(self.device)
        time_stamps = in_modalities[0].shape[2]
        QueriesNonlinearities=[]
        for i,p in enumerate(in_modalities):
            all_h = []
            for t in range(time_stamps):
                self.h, self.c = self.lstms[i](self.bn[i](p[:, :, t]), (self.h, self.c))
                all_h.append(torch.unsqueeze(self.h,dim=1))
            WghtsOfAttnWghts.append( F.softmax(torch.squeeze(self.fc_attnweights(torch.cat(all_h,dim=1))),dim=1) ) # 32 20  # BS 20  # this should be multiplied columnwise by tthe attention weight mtx
            QueriesNonlinearities.append( torch.squeeze(self.fc_querynonlinearity[i](self.h), dim=1) )

        # Project the textual/visual/audio features
        proj_x = [ x if self.input_dims[i] == self.contracted_dim else self.projs[i](x) for i,x in enumerate(in_modalities)] # BS 30 20
        proj_x = [x.permute(2,0,1) for x in proj_x] # 20 BS 30
        all_hs = []
        # Cross Modal Attention
        # standalone modality specific prioritization
        normalized_weight_priorit = self.NormModality(self.standalone12av_al_vl_OfL)
        for i in range(len(proj_x)):
            hs = []
            jj=-1
            for j in range(len(proj_x)):
                if not i == j:
                    jj += 1
                    hs.append(normalized_weight_priorit[i][jj]*self.cross_modal_trans[i][j](proj_x[i], proj_x[j], proj_x[j]))
            hs = torch.cat(hs, dim=2)
            # self atention over cross-modals
            hs = self.cross_modal_trans[i][i](hs)
            # standalone modality specific prioritization
            hs = self.NormModality( self.standalone13avl_Cm )[i] * hs
            hs = self.NormModality( self.standalone23AvVlLa_Cm)[i] * self.NormModality(self.standalone23AvVlLa_Cm)[i-1] * hs
            if type(hs) == tuple:
                hs = hs[0]
            all_hs.append(hs[-1])  ### ##TODO DIDN'T GET IT
        # MultiQuery Attention
        hs = []
        for i in range(len(proj_x)):
            query1, query2= list(set([0,1,2])-set([i]))
            hs = self.cross_modal_trans2[i](proj_x[query1],proj_x[query2],proj_x[i],proj_x[i], WghtsOfAttnWghts[i], [QueriesNonlinearities[query1], QueriesNonlinearities[query2]])
            hs = self.trans_i2[i](hs)
            # standalone modality specific prioritization
            hs= self.NormModality(self.standalone13avl_Mq)[i] * hs
            # standalone modality specific prioritization
            hs = self.NormModality(self.standalone23AvVlLa_Mq)[i] * self.NormModality(self.standalone23AvVlLa_Mq)[i-1] * hs
            if type(hs) == tuple:
                hs = hs[0]
            all_hs.append(hs[-1])

        last_hs = torch.cat(all_hs, dim=1)

        last_hs_proj = self.proj2(F.dropout(F.relu(self.proj1(last_hs)), p=self.out_dropout, training=self.training))
        last_hs_proj += last_hs

        output = self.out_layer(last_hs_proj)
        return output
