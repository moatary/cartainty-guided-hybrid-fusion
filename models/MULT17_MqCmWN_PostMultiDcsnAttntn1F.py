# -*- coding: utf-8 -*-
"""FDF (Fig. 4): same network as DGMA plus Fuzzy Decision Fusion at test time (out_spec=fuzzy): 5 membership groups, K bins, prioritised locking.

Part of: Certainty-guided hybrid fusion for multimodal behavior classification.
"""

import torch
from torch import nn
import torch.nn.functional as F
from torch.nn import Parameter

from layers.realnn.transformer import TransformerEncoder
from layers.realnn.transformer_multiquery import TransformerEncoderMultiQuery
from utils.necessary_functions import *


class permuteTensor(nn.Module):
    def __init__(self, permutation):
        super(permuteTensor, self).__init__()
        self.perm= permutation

    def forward(self, inn):
        return inn.permute(*self.perm)


class lstm_dimreducer(nn.Module):
    def __init__(self, indim, hiddim, last_n_dim=0.5):
        super(lstm_dimreducer, self).__init__()
        self.last_n_dim = last_n_dim
        self.lstm = nn.LSTMCell(indim, hiddim)
        self.hidden_dim = hiddim

    def forward(self, inn):
        ntime = inn.shape[-2]
        bs = inn.shape[0]
        self.h = torch.zeros(bs, self.hidden_dim)
        self.c = torch.zeros(bs, self.hidden_dim)
        if self.last_n_dim < 1:
            last_n_dim = int(self.last_n_dim * ntime)
        else:
            last_n_dim = self.last_n_dim
        all_h = []
        for t in range(ntime):
            self.h, self.c = self.lstm(inn[:,t,:], (self.h,self.c))
            if t> ntime-last_n_dim-1:
                all_h.append(torch.unsqueeze(self.h, dim=1))
        return torch.cat(all_h, dim=1)

class metric_over_decision(nn.Module):
    def __init__(self, metric_type, repmat=1, device= torch.device('cpu'), setting_dict={}):
        super(metric_over_decision, self).__init__()
        for key,value in setting_dict.items():
            self.__dict__.__setitem__(key,value)
        self.repmat = repmat
        self.metric_type = metric_type
        if metric_type == 'max':
            self.metric = fmax
        elif metric_type == 'maxminusmean':
            self.metric = fmaxminusmean
        elif metric_type == 'maxminuslastmax':
            self.metric = fmaxminuslastmax
        elif metric_type == 'maxminusmin':
            self.metric = fmaxminusmin
        elif metric_type == 'std':
            self.metric = fstd
        elif metric_type == 'fmeanoftopvalues':
            self.metric = fstd
        elif metric_type == 'fmeanoftopvaluesminusremnant':
            self.metric = fstd

    def forward(self, x):
        return torch.unsqueeze( self.metric(x), dim=len(x.shape)-1 ).repeat(*[1]*(len(x.shape)-1), self.repmat)

class premetric_sig_vs_sftmx(nn.Module):
    def __init__(self, metric_type='sigmoid'):
        super(premetric_sig_vs_sftmx, self).__init__()
        if metric_type =='sigmoid':
            self.func = torch.sigmoid
        elif metric_type =='softmax':
            self.func = torch.nn.Softmax(dim=-1).forward

    def forward(self, x):
        return self.func(x)

class MULT17_MqCmWN_PostMultiDcsnAttntn1F(nn.Module):
    def __init__(self, opt):

        super(MULT17_MqCmWN_PostMultiDcsnAttntn1F, self).__init__()
        self.device = opt.device
        self.input_dims = opt.input_dims
        self.contracted_dim = opt.contracted_dim
        self.logit_inside_model = True
        self.output_dim = opt.output_dim
        self.metric_type = opt.metric_type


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

        # 5. DEPENDENT modality prioritization parameters
        if opt.modality_prioritizer_case == 'PreCrssMdl':
            # reduce by dense in time layer + relu
            # reshape in unidimensional vec
            # reduce to half by another dense + relu
            # reduce to one scalar + softmaxORsigmoid
            self.PreCrssMdl_bckbn, self.PreCrssMdl_dcsn, self.PreCrssMdl_atn = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            self.PreCrssMdl_bckbn_bi, self.PreCrssMdl_dcsn_bi, self.PreCrssMdl_atn_bi= nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            for iu in range(len(self.input_dims)):
                self.PreCrssMdl_bckbn.append( nn.Sequential(
                                        permuteTensor([0,2,1]),
                                        nn.Linear(self.contracted_dim, self.contracted_dim//3), ##TODO: tune //3
                                        nn.ReLU(),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.Linear(self.contracted_dim//3, self.contracted_dim//6),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.ReLU()
                                    ) )
                self.PreCrssMdl_dcsn.append( nn.Sequential(
                                        nn.Linear(self.contracted_dim // 6, self.output_dim)
                                    ) )
                self.PreCrssMdl_atn.append( nn.Sequential(
                                        self.PreCrssMdl_dcsn[-1],
                                        premetric_sig_vs_sftmx(opt.premetric_sig_vs_sftmx),
                                        metric_over_decision(self.metric_type, repmat=7),
                                        permuteTensor([1, 0, 2])
                                    ) )

                self.PreCrssMdl_bckbn_bi.append( nn.Sequential(
                                        permuteTensor([0,2,1]),
                                        nn.Linear(2*self.contracted_dim, 2*self.contracted_dim//2),
                                        nn.ReLU(),
                                        nn.Linear(2*self.contracted_dim//2, 2*self.contracted_dim//4),
                                        nn.ReLU(),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.Linear(2*self.contracted_dim//4 , 2*self.contracted_dim//8 ),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.ReLU()
                                    ) )
                self.PreCrssMdl_dcsn_bi.append( nn.Sequential(
                                        nn.Linear(2*self.contracted_dim//8, self.output_dim)
                                    ) )
                self.PreCrssMdl_atn_bi.append( nn.Sequential(
                                        self.PreCrssMdl_dcsn_bi[-1],
                                        premetric_sig_vs_sftmx(opt.premetric_sig_vs_sftmx),
                                        metric_over_decision(self.metric_type, repmat=2),
                                        permuteTensor([1, 0, 2])
                                    ) )

        elif opt.modality_prioritizer_case == 'PreSlfAttn' or opt.modality_prioritizer_case == 'PrePrdct': #WARNING PreSlfAttn has no roles here
            self.PreSlfAttn_bckbn_Cm, self.PreSlfAttn_dcsn_Cm, self.PreSlfAttn_atn_Cm = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            self.PreSlfAttn_bckbn_bi_Cm, self.PreSlfAttn_dcsn_bi_Cm, self.PreSlfAttn_atn_bi_Cm = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            self.PreSlfAttn_bckbn_Mq, self.PreSlfAttn_dcsn_Mq, self.PreSlfAttn_atn_Mq = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            self.PreSlfAttn_bckbn_bi_Mq, self.PreSlfAttn_dcsn_bi_Mq, self.PreSlfAttn_atn_bi_Mq = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
            for iu in range(len(self.input_dims)): # FOR EACH MODALITY
                self.PreSlfAttn_bckbn_Cm.append( nn.Sequential(
                                        permuteTensor([1,0,2]), #  BS 20 30
                                        nn.Linear(2*self.contracted_dim, 2*self.contracted_dim//2),
                                        nn.ReLU(),
                                        nn.Linear(2*self.contracted_dim//2, 2*self.contracted_dim//4),
                                        nn.ReLU(),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.Linear(2*self.contracted_dim//4, 2*self.contracted_dim//8),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.ReLU()
                                             ) )
                self.PreSlfAttn_dcsn_Cm.append( nn.Sequential(
                                        nn.Linear(2*self.contracted_dim//8, self.output_dim)
                                            ) )
                self.PreSlfAttn_atn_Cm.append( nn.Sequential(
                                        self.PreSlfAttn_dcsn_Cm[-1],
                                        premetric_sig_vs_sftmx(opt.premetric_sig_vs_sftmx),
                                        metric_over_decision(self.metric_type, repmat=1),
                                        permuteTensor([1, 0, 2])
                                    ) )

                self.PreSlfAttn_bckbn_bi_Cm.append( nn.Sequential( # getting two modality vecs concatenated and fed into this
                                        permuteTensor([1,0,2]), #  BS 20 30
                                        nn.Linear(2*2*self.contracted_dim, 2*self.contracted_dim),
                                        nn.ReLU(),
                                        nn.Linear(2*self.contracted_dim, 2*self.contracted_dim//2),
                                        nn.ReLU(),
                                        nn.Linear(2*self.contracted_dim//2, 2*self.contracted_dim//4),
                                        nn.ReLU(),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.Linear(2*self.contracted_dim//4, 2*self.contracted_dim//4 //2),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.ReLU()
                                    ) )
                self.PreSlfAttn_dcsn_bi_Cm.append( nn.Sequential(
                                        nn.Linear(2*self.contracted_dim//8, self.output_dim)
                                    ) )
                self.PreSlfAttn_atn_bi_Cm.append( nn.Sequential(
                                        self.PreSlfAttn_dcsn_bi_Cm[-1],
                                        premetric_sig_vs_sftmx(opt.premetric_sig_vs_sftmx),
                                        metric_over_decision(self.metric_type, repmat=1),
                                        permuteTensor([1, 0, 2])
                                    ) )

                self.PreSlfAttn_bckbn_Mq.append( nn.Sequential(
                                        permuteTensor([1,0,2]), #  BS 20 30
                                        nn.Linear(self.contracted_dim, self.contracted_dim//2),
                                        nn.ReLU(),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.Linear(2*self.contracted_dim//4, 2*self.contracted_dim//8),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.ReLU(),
                                    ) )
                self.PreSlfAttn_dcsn_Mq.append( nn.Sequential(
                                        nn.Linear(2*self.contracted_dim//8, self.output_dim)
                                    ) )
                self.PreSlfAttn_atn_Mq.append( nn.Sequential(
                                        self.PreSlfAttn_dcsn_Mq[-1],
                                        premetric_sig_vs_sftmx(opt.premetric_sig_vs_sftmx),
                                        metric_over_decision(self.metric_type, repmat=1),
                                        permuteTensor([1, 0, 2])
                                    ) )

                self.PreSlfAttn_bckbn_bi_Mq.append(nn.Sequential(  # getting two modality vecs concatenated and fed into this
                                        permuteTensor([1, 0, 2]),  # BS 20 30
                                        nn.Linear(2*self.contracted_dim, self.contracted_dim),
                                        nn.ReLU(),
                                        nn.Linear(self.contracted_dim, self.contracted_dim//2),
                                        nn.ReLU(),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.Linear(self.contracted_dim//2, self.contracted_dim//4),
                                        nn.Dropout(self.self_attn_dropout),
                                        nn.ReLU(),
                ))
                self.PreSlfAttn_dcsn_bi_Mq.append( nn.Sequential(
                                        nn.Linear(self.contracted_dim//4, self.output_dim)
                                    ) )
                self.PreSlfAttn_atn_bi_Mq.append( nn.Sequential(
                                        self.PreSlfAttn_dcsn_bi_Mq[-1],
                                        premetric_sig_vs_sftmx(opt.premetric_sig_vs_sftmx),
                                        metric_over_decision(self.metric_type, repmat=1),
                                        permuteTensor([1, 0, 2])
                                    ) )

        self.modality_prioritizer_case = opt.modality_prioritizer_case
        self.dependent12av_al_vl, self.dependent12av_al_vl_req_grad = opt.dependent12av_al_vl, opt.dependent12av_al_vl_req_grad
        self.dependent13avl_cm, self.dependent13avl_cm_req_grad = opt.dependent13avl_cm, opt.dependent13avl_cm_req_grad
        self.dependent13avl_mq, self.dependent13avl_mq_req_grad = opt.dependent13avl_mq, opt.dependent13avl_mq_req_grad
        self.dependent23avvlla_cm, self.dependent23avvlla_cm_req_grad = opt.dependent23avvlla_cm, opt.dependent23avvlla_cm_req_grad
        self.dependent23avvlla_mq, self.dependent23avvlla_mq_req_grad = opt.dependent23avvlla_mq, opt.dependent23avvlla_mq_req_grad

        if opt.normmodalitypriorit == 'nothing':
            self.NormModality = tIdenticalFunc
        elif opt.normmodalitypriorit == 'SoftmaxOverModalities':
            self.NormModality = tsoftmax
        else:
            self.NormModality = tIdenticalFunc

        self.enough_with_another_decision1 = opt.enough_with_another_decision1
        self.enough_with_another_decision2 = opt.enough_with_another_decision2
        self.enough_with_another_decision3 = opt.enough_with_another_decision3
        # loss/output specifications
        self.loss_spec = opt.loss_spec
        self.out_spec =  opt.out_spec
        if self.loss_spec == 'mean':
            self.loss_spec_procedure=['sum','sum']
            self.loss_spec_weights = torch.ones((50,1))
        elif self.loss_spec == 'meanmean':
            self.loss_spec_procedure = ['mean', 'sum']
            self.loss_spec_weights = torch.ones((50,1))
        elif self.loss_spec == 'maxmean':
            self.loss_spec_procedure= ['max','mean']
            self.loss_spec_weights = None
        elif self.loss_spec == 'max':
            self.loss_spec_procedure= ['max','max']
            self.loss_spec_weights = None
        elif self.loss_spec == 'maxweight':
            self.loss_spec_procedure = ['max', 'weight']
            self.loss_spec_weights = Parameter(torch.ones((10,1)))
        elif self.loss_spec == 'meanweight':
            self.loss_spec_procedure = ['mean','weight']
            self.loss_spec_weights = Parameter(torch.ones((10,1)))
        elif self.loss_spec == 'weight':
            self.loss_spec_procedure = ['weight','sum']
            self.loss_spec_weights = Parameter(torch.ones((50,1)))
        elif self.loss_spec == 'maxattn':
            self.loss_spec_procedure = ['max','attn']
            self.loss_spec_weights = Parameter(torch.ones((10,1)))
        elif self.loss_spec == 'meanattn':
            self.loss_spec_procedure = ['max','attn']
            self.loss_spec_weights = Parameter(torch.ones((10,1)))
            pass
        elif self.loss_spec == 'attn':
            self.loss_spec_procedure = ['attn']
            self.loss_spec_weights = Parameter(torch.ones((50,1)))
            pass
        elif self.loss_spec == 'attnattn':
            self.loss_spec_procedure = ['attn','attn']
            self.loss_spec_weights = Parameter(torch.ones((50,1)))
            pass
        elif self.loss_spec == 'attn_unlog':
            self.loss_spec_procedure = ['attn']
            self.loss_spec_weights = Parameter(torch.ones((50,1)))
            pass
        elif self.loss_spec == 'maxdep':
            self.loss_spec_procedure = ['max','dep']
            self.loss_spec_weights = nn.Sequential(
                nn.Linear(self.output_dim, 10),
            )
            pass
        elif self.loss_spec == 'meandep':
            self.loss_spec_procedure = ['max','dep']
            self.loss_spec_weights = nn.Sequential(
                nn.Linear(self.output_dim, 10),
            )
        elif self.loss_spec == 'dep':
            self.loss_spec_procedure = ['dep']
            self.loss_spec_weights = nn.Sequential(
                nn.Linear(self.output_dim, 30),
            )
            pass
        elif self.loss_spec == 'depdep':
            self.loss_spec_procedure = ['dep','dep']
            self.loss_spec_weights = nn.Sequential(
                nn.Linear(self.output_dim, 30),
            )
        # elif self.loss_spec == 'beforetemporaldecisionmean!' ##TODO IMPLEMENT IT AS MABADA
        #     pass

        ## Fuzzy Decision specifications
        self.prioritized_membershipgroup = [int(itm)-1 for itm in str(opt.prioritized_membershipgroup)]

        self.fuzzy_groups=[]
        strings_dct = [ 'tunable_num_of_memberships', 'tunable_weight_of_memberships', 'ranges_of_memberships', 'valence_of_assignment', 'membership_returner', 'count_in_score' ]
        if opt.enabled_grp1_maxprobintensity:
            params = [opt.tunable_num_of_memberships_grp1,opt.tunable_weight_of_memberships_grp1,[-1.0,1.0],1,fzzy_grp1_maxprobintensity,1 ]
            self.fuzzy_groups.append(dict( list(zip( strings_dct, params )) ))
        if opt.enabled_grp2_posmodalitypercentage:
            params = [opt.tunable_num_of_memberships_grp2,opt.tunable_weight_of_memberships_grp2,[0.0,1.0],1,fzzy_grp2_posmodalitypercentage,1]
            self.fuzzy_groups.append(dict( list(zip( strings_dct, params )) ))
        if opt.enabled_grp3_3modalprobintensity:
            params = [opt.tunable_num_of_memberships_grp3,opt.tunable_weight_of_memberships_grp3,[-1.0,1.0],1,fzzy_grp3_3modalprobintensity,1]
            self.fuzzy_groups.append(dict( list(zip( strings_dct, params )) ))
        if opt.enabled_grp4_modalsclosenessmetric:
            if opt.metric4_grp4_modalscloseness == 'maxminusmin':
                params = [opt.tunable_num_of_memberships_grp4,opt.tunable_weight_of_memberships_grp4,[-2.0,2.0],-1,fzzy_grp4_modalsclosenessmetric_maxminusmin,1]
            elif opt.metric4_grp4_modalscloseness == 'maxminuslastmax':
                params = [opt.tunable_num_of_memberships_grp4,opt.tunable_weight_of_memberships_grp4,[-2.0,2.0],-1,fzzy_grp4_modalsclosenessmetric_maxminuslastmax,1]
            elif opt.metric4_grp4_modalscloseness == 'maxminusmean':
                params = [opt.tunable_num_of_memberships_grp4,opt.tunable_weight_of_memberships_grp4,[-2.0,2.0],-1,fzzy_grp4_modalsclosenessmetric_maxminusmean,1]
            elif opt.metric4_grp4_modalscloseness == 'std':
                params = [opt.tunable_num_of_memberships_grp4,opt.tunable_weight_of_memberships_grp4,[-1.0,1.0],-1,fzzy_grp4_modalsclosenessmetric_std,1]
            self.fuzzy_groups.append(dict( list(zip( strings_dct, params )) ))
        if opt.enabled_grp5_labelsaliencymetric:
            if opt.metric4_grp5_labelsaliency == 'valueminusmax_aom':
                params = [opt.tunable_num_of_memberships_grp5,opt.tunable_weight_of_memberships_grp5,[-4.0,0.0],1,fzzy_grp5_labelsaliency_valueminusmax_aom,1]
            elif opt.metric4_grp5_labelsaliency == 'valueminusmax_mom':
                params = [opt.tunable_num_of_memberships_grp5,opt.tunable_weight_of_memberships_grp5,[-4.0,0.0],1,fzzy_grp5_labelsaliency_valueminusmax_mom,1]
            elif opt.metric4_grp5_labelsaliency == 'valueminusmin_aom':
                params = [opt.tunable_num_of_memberships_grp5,opt.tunable_weight_of_memberships_grp5,[-2.0,2.0],1,fzzy_grp5_labelsaliency_valueminusmin_aom,1]
            elif opt.metric4_grp5_labelsaliency == 'valueminusmin_mom':
                params = [opt.tunable_num_of_memberships_grp5,opt.tunable_weight_of_memberships_grp5,[-2.0,2.0],1,fzzy_grp5_labelsaliency_valueminusmin_mom,1]
            elif opt.metric4_grp5_labelsaliency == 'valueminusmean_aom':
                params = [opt.tunable_num_of_memberships_grp5,opt.tunable_weight_of_memberships_grp5,[-6.0,2.0],1,fzzy_grp5_labelsaliency_valueminusmean_aom,1]
            elif opt.metric4_grp5_labelsaliency == 'valueminusmean_mom':
                params = [opt.tunable_num_of_memberships_grp5,opt.tunable_weight_of_memberships_grp5,[-6.0,2.0],1,fzzy_grp5_labelsaliency_valueminusmean_mom,1]
            self.fuzzy_groups.append(dict( list(zip( strings_dct, params )) ))
        if opt.enabled_grp6_2modalprobintensity:
            params = [4,1.0,[-1.0,1.0],1,fzzy_grp6_2modalprobintensity,0]
            self.fuzzy_groups.append(dict( list(zip( strings_dct, params )) ))
        if opt.enabled_grp7_1modalprobintensity:
            params = [4,1.0,[-1.0,1.0],1,fzzy_grp7_1modalprobintensity,0]
            self.fuzzy_groups.append(dict( list(zip( strings_dct, params )) ))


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
        proj_x0 = [ x if self.input_dims[i] == self.contracted_dim else self.projs[i](x) for i,x in enumerate(in_modalities)] # BS 30 20

        unimodal_decisions=[]
        unimodal_decisions_indices =[]
        unimodal_decisions_alreadyset=False
        bimodal_decisions=[]
        bimodal_decisions_indices =[]
        bimodal_decisions_alreadyset = False
        trimodal_decisions=[]
        trimodal_decisions_indices =[]
        trimodal_decisions_alreadyset = False
        # NEW # ModalityPrioritization       # use proj_x00
        if self.modality_prioritizer_case == 'PreCrssMdl':
            if self.dependent12av_al_vl ==1:
                normalized_weight_priorit = [ self.NormModality(torch.cat([self.PreCrssMdl_atn[(iu+1)%3](self.PreCrssMdl_bckbn[(iu+1)%3](proj_x0[(iu+1)%3]))[:,:,iu:iu+1:1], self.PreCrssMdl_atn[(iu+2)%3](self.PreCrssMdl_bckbn[(iu+2)%3](proj_x0[(iu+2)%3]))[:,:,iu:iu+1:1] ], dim=2)) for iu in range(3)]
                if not self.dependent12av_al_vl_req_grad:
                    normalized_weight_priorit = normalized_weight_priorit.detach()
                if not unimodal_decisions_alreadyset:
                    unimodal_decisions.extend( [ torch.mean(F.log_softmax( self.PreCrssMdl_dcsn[iu](self.PreCrssMdl_bckbn[iu](proj_x0[iu])) , dim=-1), dim=1) for iu in range(3)] )
                    unimodal_decisions_indices.extend([0,1,2])
                    unimodal_decisions_alreadyset = self.enough_with_another_decision1
            else:
                normalized_weight_priorit = [torch.tensor([[[1.,1.]]*proj_x0[0].shape[0]], requires_grad=False) for _ in range(3)]
            if self.dependent13avl_cm ==1:
                dependent13avl_Cm = self.NormModality(torch.cat([self.PreCrssMdl_atn[iu](self.PreCrssMdl_bckbn[iu](proj_x0[iu]))[:,:,3:4:1] for iu in range(3) ], dim=2))
                if not self.dependent13avl_cm_req_grad:
                    dependent13avl_Cm = dependent13avl_Cm.detach()
                if not unimodal_decisions_alreadyset:
                    unimodal_decisions.extend( [ torch.mean(F.log_softmax( self.PreCrssMdl_dcsn[iu](self.PreCrssMdl_bckbn[iu](proj_x0[iu])) , dim=-1), dim=1)  for iu in range(3)])
                    unimodal_decisions_indices.extend([0, 1, 2])
                    unimodal_decisions_alreadyset = self.enough_with_another_decision1
            else:
                dependent13avl_Cm = torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)
            if self.dependent13avl_mq ==1:
                dependent13avl_Mq = self.NormModality(torch.cat([self.PreCrssMdl_atn[iu](self.PreCrssMdl_bckbn[iu](proj_x0[iu]))[:,:,4:5:1] for iu in range(3) ], dim=2))
                if not self.dependent13avl_mq_req_grad:
                    dependent13avl_Mq = dependent13avl_Mq.detach()
                if not unimodal_decisions_alreadyset:
                    unimodal_decisions.extend([torch.mean(F.log_softmax( self.PreCrssMdl_dcsn[iu](self.PreCrssMdl_bckbn[iu](proj_x0[iu])), dim=-1), dim=1) for iu in range(3)])
                    unimodal_decisions_indices.extend([0, 1, 2])
                    unimodal_decisions_alreadyset = self.enough_with_another_decision1
            else:
                dependent13avl_Mq = torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)
            if self.dependent23avvlla_cm ==1:
                dependent23AvVlLa_Cm = self.NormModality(torch.cat([self.PreCrssMdl_atn_bi[iu](self.PreCrssMdl_bckbn_bi[iu](torch.cat([proj_x0[iu], proj_x0[iu-1]], dim=1)))[:,:,0:1:1] for iu in range(3) ], dim=2))
                if not self.dependent23avvlla_cm_req_grad:
                    dependent23AvVlLa_Cm = dependent23AvVlLa_Cm.detach()
                if not bimodal_decisions_alreadyset:
                    bimodal_decisions.extend( [torch.mean(F.log_softmax( self.PreCrssMdl_dcsn_bi[iu](self.PreCrssMdl_bckbn_bi[iu](torch.cat([proj_x0[iu], proj_x0[iu-1]], dim=1))), dim=-1), dim=1) for iu in range(3) ] )
                    bimodal_decisions_indices.extend([3, 4, 5])
                    bimodal_decisions_alreadyset = self.enough_with_another_decision2
            else:
                dependent23AvVlLa_Cm =torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)
            if self.dependent23avvlla_mq ==1:
                dependent23AvVlLa_Mq = self.NormModality(torch.cat([self.PreCrssMdl_atn_bi[iu](self.PreCrssMdl_bckbn_bi[iu](torch.cat([proj_x0[iu],proj_x0[iu-1]], dim=1)))[:,:,1:2:1] for iu in range(3) ], dim=2))
                if not self.dependent23avvlla_mq_req_grad:
                    dependent23AvVlLa_Mq = dependent23AvVlLa_Mq.detach()
                if not bimodal_decisions_alreadyset:
                    bimodal_decisions.extend( [torch.mean(F.log_softmax( self.PreCrssMdl_dcsn_bi[iu](self.PreCrssMdl_bckbn_bi[iu](torch.cat([proj_x0[iu], proj_x0[iu-1]], dim=1))), dim=-1), dim=1)  for iu in range(3) ] )
                    bimodal_decisions_indices.extend([3, 4, 5])
                    bimodal_decisions_alreadyset = self.enough_with_another_decision2
            else:
                dependent23AvVlLa_Mq =torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)
        else:
            normalized_weight_priorit = torch.tensor([[[[1.,1.]]*proj_x0[0].shape[0]], [[[1.,1.]]*proj_x0[0].shape[0]], [[[1.,1.]]*proj_x0[0].shape[0]] ],requires_grad=False)


        # Cross Modal Attention
        proj_x = [x.permute(2,0,1) for x in proj_x0] # 20 BS 30
        all_the_hs =[]
        all_the_hs11 =[]
        all_hs = []
        for i in range(len(proj_x)):
            hs = []
            jj=-1
            for j in range(len(proj_x)):
                if not i == j:
                    jj += 1
                    hs.append(normalized_weight_priorit[i][:,:,jj:jj+1:1]*self.cross_modal_trans[i][j](proj_x[i], proj_x[j], proj_x[j]))
            hs = torch.cat(hs, dim=2)
            if type(hs) == tuple:
                hs = hs[0]
            all_the_hs.append(hs)

        # NEW # ModalityPrioritization# dependent modality specific prioritization (crossmodal)
        if self.modality_prioritizer_case == 'PreSlfAttn':
            if self.dependent13avl_cm ==1:
                dependent13avl_Cm = self.NormModality( torch.cat([self.PreSlfAttn_atn_Cm[iu](self.PreSlfAttn_bckbn_Cm[iu](all_the_hs[iu]))[:,:,0:1:1] for iu in range(3)], dim=2) )
                if not self.dependent13avl_cm_req_grad:
                    dependent13avl_Cm = dependent13avl_Cm.detach()
                if not unimodal_decisions_alreadyset:
                    unimodal_decisions.extend( [torch.mean(F.log_softmax( self.PreSlfAttn_dcsn_Cm[iu](self.PreSlfAttn_bckbn_Cm[iu](all_the_hs[iu])), dim=-1), dim=1) for iu in range(3)])
                    unimodal_decisions_indices.extend([0, 1, 2])
                    unimodal_decisions_alreadyset = self.enough_with_another_decision1
            else:
                dependent13avl_Cm =torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)
            if self.dependent23avvlla_cm ==1:
                dependent23AvVlLa_Cm = self.NormModality( torch.cat([self.PreSlfAttn_atn_bi_Cm[iu](self.PreSlfAttn_bckbn_bi_Cm[iu](torch.cat([all_the_hs[iu],all_the_hs[iu-1]], dim=-1)))[:,:,0:1:1] for iu in range(3)], dim=2) )
                if not self.dependent23avvlla_cm_req_grad:
                    dependent23AvVlLa_Cm = dependent23AvVlLa_Cm.detach()
                if not bimodal_decisions_alreadyset:
                    bimodal_decisions.extend( [torch.mean(F.log_softmax( self.PreSlfAttn_dcsn_bi_Cm[iu](self.PreSlfAttn_bckbn_bi_Cm[iu](torch.cat([all_the_hs[iu],all_the_hs[iu-1]], dim=-1))), dim=-1), dim=1) for iu in range(3) ] )
                    bimodal_decisions_indices.extend([3, 4, 5])
                    bimodal_decisions_alreadyset = self.enough_with_another_decision2
            else:
                dependent23AvVlLa_Cm =torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)

        for i in range(len(proj_x)):
            # self atention over cross-modals
            hs = self.cross_modal_trans[i][i](all_the_hs[i])
            all_the_hs11.append(hs)

        # NEW # ModalityPrioritization# dependent modality specific prioritization (crossmodal)
        if self.modality_prioritizer_case == 'PrePrdct':
            if self.dependent13avl_cm == 1:
                dependent13avl_Cm = self.NormModality( torch.cat([self.PreSlfAttn_atn_Cm[iu](self.PreSlfAttn_bckbn_Cm[iu](all_the_hs11[iu]))[:,:,0:1:1] for iu in range(3)], dim=2) )
                if not self.dependent13avl_cm_req_grad:
                    dependent13avl_Cm = dependent13avl_Cm.detach()
                if not unimodal_decisions_alreadyset:
                    unimodal_decisions.extend( [torch.mean(F.log_softmax( self.PreSlfAttn_dcsn_Cm[iu](self.PreSlfAttn_bckbn_Cm[iu](all_the_hs11[iu])), dim=-1), dim=1) for iu in range(3)])
                    unimodal_decisions_indices.extend([0, 1, 2])
                    unimodal_decisions_alreadyset = self.enough_with_another_decision1
            else:
                dependent13avl_Cm =torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)
            if self.dependent23avvlla_cm == 1:
                dependent23AvVlLa_Cm = self.NormModality( torch.cat([self.PreSlfAttn_atn_bi_Cm[iu](self.PreSlfAttn_bckbn_bi_Cm[iu](torch.cat([all_the_hs11[iu],all_the_hs11[iu-1]], dim=-1)))[:,:,0:1:1] for iu in range(3)], dim=2) )
                if not self.dependent23avvlla_cm_req_grad:
                    dependent23AvVlLa_Cm = dependent23AvVlLa_Cm.detach()
                if not bimodal_decisions_alreadyset:
                    bimodal_decisions.extend( [torch.mean(F.log_softmax( self.PreSlfAttn_dcsn_bi_Cm[iu](self.PreSlfAttn_bckbn_bi_Cm[iu](torch.cat([all_the_hs11[iu],all_the_hs11[iu-1]], dim=-1))), dim=-1), dim=1) for iu in range(3) ] )
                    bimodal_decisions_indices.extend([3, 4, 5])
                    bimodal_decisions_alreadyset = self.enough_with_another_decision2
            else:
                dependent23AvVlLa_Cm =torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)

        for i, hs in enumerate(all_the_hs):
            ##TODO: multiply by modalityPrioritization
            hs =  dependent13avl_Cm[:,:,i:i+1:1] * hs
            hs =  dependent23AvVlLa_Cm[:,:,i:i+1:1] * torch.unsqueeze(dependent23AvVlLa_Cm[:,:,(i+1)%3], dim=2) * hs
            all_hs.append(torch.sum(hs,dim=0))  #  all_hs.append(hs[-1]) #TODO: LATER REPLACE IT BY ALL TEMPORAL ELEMENTS

        # MultiQuery Attention
        hs = []
        all_the_hs2= []
        all_the_hs22= []
        for i in range(len(proj_x)):
            query1, query2= list(set([0,1,2])-set([i]))
            hs = self.cross_modal_trans2[i](proj_x[query1],proj_x[query2],proj_x[i],proj_x[i], WghtsOfAttnWghts[i], [QueriesNonlinearities[query1], QueriesNonlinearities[query2]])
            if type(hs) == tuple:
                hs = hs[0]
            all_the_hs2.append(hs)

        # NEW # ModalityPrioritization # dependent modality specific prioritization (multiquery)
        if self.modality_prioritizer_case == 'PreSlfAttn':
            if self.dependent13avl_mq ==1:
                dependent13avl_Mq = self.NormModality( torch.cat([self.PreSlfAttn_atn_Mq[iu](self.PreSlfAttn_bckbn_Mq[iu](all_the_hs2[iu]))[:,:,0:1:1] for iu in range(3)], dim=2) )
                if not self.dependent13avl_mq_req_grad:
                    dependent13avl_Mq = dependent13avl_Mq.detach()
                if not unimodal_decisions_alreadyset:
                    unimodal_decisions.extend( [torch.mean(F.log_softmax( self.PreSlfAttn_dcsn_Mq[iu](self.PreSlfAttn_bckbn_Mq[iu](all_the_hs2[iu])), dim=-1), dim=1) for iu in range(3)])
                    unimodal_decisions_indices.extend([0, 1, 2])
                    unimodal_decisions_alreadyset = self.enough_with_another_decision1

            else:
                dependent13avl_Mq =torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)
            if self.dependent23avvlla_mq ==1:
                dependent23AvVlLa_Mq = self.NormModality( torch.cat([self.PreSlfAttn_atn_bi_Mq[iu](self.PreSlfAttn_bckbn_bi_Mq[iu](torch.cat([all_the_hs2[iu],all_the_hs2[iu-1]], dim=-1)))[:,:,0:1:1] for iu in range(3)], dim=2) )
                if not self.dependent23avvlla_mq_req_grad:
                    dependent23AvVlLa_Mq = dependent23AvVlLa_Mq.detach()
                if not bimodal_decisions_alreadyset:
                    bimodal_decisions.extend( [torch.mean(F.log_softmax( self.PreSlfAttn_dcsn_bi_Mq[iu](self.PreSlfAttn_bckbn_bi_Mq[iu](torch.cat([all_the_hs2[iu],all_the_hs2[iu-1]], dim=-1))), dim=-1), dim=1) for iu in range(3) ] )
                    bimodal_decisions_indices.extend([3, 4, 5])
                    bimodal_decisions_alreadyset = self.enough_with_another_decision2

            else:
                dependent23AvVlLa_Mq =torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)

        ## self attention
        for i in range(len(proj_x)):
            hs = self.trans_i2[i](all_the_hs2[i])
            all_the_hs22.append(hs)

        # NEW # ModalityPrioritization # dependent modality specific prioritization (multiquery)
        if self.modality_prioritizer_case == 'PrePrdct':
            if self.dependent13avl_mq ==1:
                dependent13avl_Mq = self.NormModality( torch.cat([self.PreSlfAttn_atn_Mq[iu](self.PreSlfAttn_bckbn_Mq[iu](all_the_hs22[iu]))[:,:,0:1:1] for iu in range(3)], dim=2) )
                if not self.dependent13avl_mq_req_grad:
                    dependent13avl_Mq = dependent13avl_Mq.detach()
                if not unimodal_decisions_alreadyset:
                    unimodal_decisions.extend( [torch.mean(F.log_softmax( self.PreSlfAttn_dcsn_Mq[iu](self.PreSlfAttn_bckbn_Mq[iu](all_the_hs22[iu])), dim=-1), dim=1) for iu in range(3)])
                    unimodal_decisions_indices.extend([0, 1, 2])
                    unimodal_decisions_alreadyset = self.enough_with_another_decision1

            else:
                dependent13avl_Mq = torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)
            if self.dependent23avvlla_mq ==1:
                dependent23AvVlLa_Mq = self.NormModality( torch.cat([self.PreSlfAttn_atn_bi_Mq[iu](self.PreSlfAttn_bckbn_bi_Mq[iu](torch.cat([all_the_hs22[iu],all_the_hs22[iu-1]], dim=-1)))[:,:,0:1:1] for iu in range(3)], dim=2) )
                if not self.dependent23avvlla_mq_req_grad:
                    dependent23AvVlLa_Mq = dependent23AvVlLa_Mq.detach()
                if not bimodal_decisions_alreadyset:
                    bimodal_decisions.extend( [torch.mean(F.log_softmax( self.PreSlfAttn_dcsn_bi_Mq[iu](self.PreSlfAttn_bckbn_bi_Mq[iu](torch.cat([all_the_hs22[iu],all_the_hs22[iu-1]], dim=-1))), dim=-1), dim=1) for iu in range(3) ] )
                    bimodal_decisions_indices.extend([3, 4, 5])
                    bimodal_decisions_alreadyset = self.enough_with_another_decision2

            else:
                dependent23AvVlLa_Mq =torch.tensor([[[1.,1.,1.]]*proj_x0[0].shape[0]], requires_grad=False)

        for i, hs in enumerate(all_the_hs2):
            ##TODO: multiply by modalityPrioritization
            hs =  dependent13avl_Mq[:,:,i:i+1:1] * hs
            hs = dependent23AvVlLa_Mq[:,:,i:i+1:1] * torch.unsqueeze(dependent23AvVlLa_Mq[:,:,(i+1)%3], dim=2) * hs
            all_hs.append(torch.sum(hs,dim=0))  #  all_hs.append(hs[-1])

        last_hs = torch.cat(all_hs, dim=1)

        last_hs_proj = self.proj2(F.dropout(F.relu(self.proj1(last_hs)), p=self.out_dropout, training=self.training))
        last_hs_proj += last_hs

        output = self.out_layer(last_hs_proj)
        trimodal_decisions=[F.log_softmax(output, dim=-1)]
        trimodal_decisions_indices =[6]
        trimodal_decisions_alreadyset = self.enough_with_another_decision3

        ## Multi-decision Pipeline:
        # take logsoftmax from all the outputs
        if self.training == True or self.out_spec == 'loss_spec':
            if self.logit_inside_model==True:
                modalsDcsn= []
                modalsDcsn.append( torch.cat([torch.unsqueeze(itm, dim=2) for itm in unimodal_decisions], dim=2) )
                modalsDcsn.append( torch.cat([torch.unsqueeze(itm, dim=2) for itm in bimodal_decisions], dim=2) )
                modalsDcsn.append( torch.cat([torch.unsqueeze(itm, dim=2) for itm in trimodal_decisions], dim=2) )
                # loss specifications
                if len(self.loss_spec_procedure)==1:
                    if 'attn' in self.loss_spec_procedure:
                        if '_unlog' in self.loss_spec:
                            for ii,itm in enumerate(modalsDcsn):
                                modalsDcsn[ii]= torch.exp(itm)
                        lastshape, currentshape=0, 0
                        for ii, itm in enumerate(modalsDcsn):
                            lastshape = currentshape
                            currentshape += itm.shape[2]
                            modalsDcsn[ii] = torch.matmul(itm, torch.sigmoid(self.loss_spec_weights[lastshape:currentshape, :]))
                        modalsDcsn3= torch.sum( torch.cat(modalsDcsn, dim=2), dim=-1)
                    elif 'dep' in self.loss_spec_procedure:
                        lastshape, currentshape=0, 0
                        for ii, itm in enumerate(modalsDcsn):
                            lastshape = currentshape
                            currentshape += itm.shape[2]
                            modalsDcsn[ii] = torch.sum( torch.unsqueeze(torch.softmax(self.loss_spec_weights(torch.mean(itm,dim=-1))[:,lastshape:currentshape], dim=-1), dim=1) * itm, dim=-1, keepdim=True)

                        modalsDcsn3= torch.sum( torch.cat(modalsDcsn, dim=2), dim=-1)
                else: # len(self.loss_spec_procedure)<>1
                    # first stage
                    lastshape, currentshape = 0, 0
                    if self.loss_spec_procedure[0] == 'max':
                        modalsDcsn2= [torch.max(itm, dim=2, keepdim=True).values for itm in modalsDcsn]
                    elif self.loss_spec_procedure[0] == 'sum':
                        modalsDcsn2= [torch.sum(itm, dim=2, keepdim=True) for itm in modalsDcsn]
                    elif self.loss_spec_procedure[0] == 'mean':
                        modalsDcsn2= [torch.mean(itm, dim=2, keepdim=True) for itm in modalsDcsn]
                    elif self.loss_spec_procedure[0] == 'weight':
                        for ii, itm in enumerate(modalsDcsn):
                            lastshape = currentshape
                            currentshape += itm.shape[2]
                            modalsDcsn[ii] = torch.matmul(itm, torch.sigmoid(self.loss_spec_weights[lastshape:currentshape, :]))
                        modalsDcsn2 = modalsDcsn
                    elif self.loss_spec_procedure[0] == 'attn':
                        for ii, itm in enumerate(modalsDcsn):
                            lastshape = currentshape
                            currentshape += itm.shape[2]
                            modalsDcsn[ii] = torch.matmul(itm, torch.softmax(self.loss_spec_weights[lastshape:currentshape, :], dim=0))
                        modalsDcsn2 = modalsDcsn
                    elif self.loss_spec_procedure[0] == 'dep':
                        for ii, itm in enumerate(modalsDcsn):
                            lastshape = currentshape
                            currentshape += itm.shape[2]
                            modalsDcsn[ii] = torch.sum( torch.unsqueeze( torch.softmax(self.loss_spec_weights(torch.mean(itm,dim=-1))[:,lastshape:currentshape], dim=-1)       , dim=1) * itm, dim=-1, keepdim=True)
                        modalsDcsn2 = modalsDcsn
                    #   second stage
                    if self.loss_spec_procedure[1] == 'max':
                        modalsDcsn3 = torch.max(torch.cat(modalsDcsn2, dim=2), dim=-1).values
                    elif self.loss_spec_procedure[1] == 'sum' or self.loss_spec_procedure[1] == 'mean':
                        modalsDcsn3 = torch.sum(torch.cat(modalsDcsn2, dim=2), dim=-1)
                    elif self.loss_spec_procedure[1] == 'weight':
                        modalsDcsn3 = torch.cat(modalsDcsn2, dim=2)
                        lastshape = currentshape
                        currentshape += modalsDcsn3.shape[-1]
                        modalsDcsn3 = torch.matmul(modalsDcsn3, torch.sigmoid(self.loss_spec_weights[lastshape:currentshape, :]))[:,:,0]
                    elif self.loss_spec_procedure[1] == 'attn':
                        modalsDcsn3 = torch.cat(modalsDcsn2, dim=2)
                        lastshape = currentshape
                        currentshape += modalsDcsn3.shape[-1]
                        modalsDcsn3 = torch.matmul(modalsDcsn3, torch.softmax(self.loss_spec_weights[lastshape:currentshape, :], dim=0))[:,:,0]
                    elif self.loss_spec_procedure[1] == 'dep':
                        modalsDcsn3 = torch.cat(modalsDcsn2, dim=2)
                        lastshape = currentshape
                        currentshape += modalsDcsn3.shape[-1]
                        modalsDcsn3 = torch.sum( torch.unsqueeze( torch.softmax(self.loss_spec_weights(torch.mean(modalsDcsn3,dim=-1))[:,lastshape:currentshape], dim=-1), dim=1) * modalsDcsn3, dim=-1, keepdim=True)

                return modalsDcsn3
            else:
                return output

        else:
            # output specifications
            if self.out_spec == 'out':
                return output
            elif self.out_spec == 'maxout':
                modalsDcsn= []
                modalsDcsn.append( torch.cat([torch.unsqueeze(itm, dim=2) for itm in unimodal_decisions], dim=2) )
                modalsDcsn.append( torch.cat([torch.unsqueeze(itm, dim=2) for itm in bimodal_decisions], dim=2) )
                modalsDcsn.append( torch.cat([torch.unsqueeze(itm, dim=2) for itm in trimodal_decisions], dim=2) )
                modalsDcsn2 = [torch.max(itm, dim=2, keepdim=True).values for itm in modalsDcsn]
                modalsDcsn3 = torch.max(torch.cat(modalsDcsn2, dim=2), dim=-1).values
                return modalsDcsn3
            elif self.out_spec == 'fuzzy':
                ## Fuzzy decisions
                probs = torch.cat([torch.unsqueeze(torch.exp(itm), dim=2) for itm in unimodal_decisions + bimodal_decisions + trimodal_decisions], dim=2)
                probs = probs.detach()
                # ##WARNING : Problem specific:
                explogits = (probs[:, 1::2, :] - probs[:, 0::2, :]) / (1e-15 + 1*torch.max( torch.abs(probs).view(probs.shape[0], int(probs.shape[1] / 2), 2, probs.shape[2]), dim=2).values)

                out = torch.zeros(probs.shape[:2], device=self.device)
                decisions_indices = unimodal_decisions_indices + bimodal_decisions_indices + trimodal_decisions_indices
                scores = torch.zeros(explogits.shape[:2], device=self.device)
                self.prioritized_membershipgroup= np.array(self.prioritized_membershipgroup)[np.array(self.prioritized_membershipgroup)<len(self.fuzzy_groups)]
                indicess= self.prioritized_membershipgroup.tolist() + list(set(list(range(1,len(self.fuzzy_groups))))- set(self.prioritized_membershipgroup))
                still_not_locked = torch.ones(explogits.shape[:2], device=self.device)
                for numer in indicess:
                    group= self.fuzzy_groups[numer]# get memberships
                    memberships = group['membership_returner'](explogits, decisions_indices)
                    # membership ranges
                    nm, rm = group['tunable_num_of_memberships'], group['ranges_of_memberships']
                    # ##TODO: Make range pr membership tunable
                    ranges_min = [ rm[0]+ i*(rm[1]-rm[0])/nm for i in range(nm) ]
                    ranges_max = ranges_min[1:] + [rm[1]]
                    wm, va = group['tunable_weight_of_memberships'], group['valence_of_assignment']
                    score_symmetric = [va*wm*(-1+ i*2/(nm-1)) for i in range(nm)]
                    scr = torch.zeros(explogits.shape[:2], device=self.device)
                    if group['count_in_score']:
                        for ii, (mn,mx,ss) in enumerate(zip(ranges_min, ranges_max, score_symmetric)):
                            scr += (memberships >= mn).float() * (memberships < mx).float() * ss
                    if numer in self.prioritized_membershipgroup:
                        chk1 = (memberships < ranges_max[int(nm/5)]).float()
                        chk2 = (memberships >= ranges_min[-1-int(nm/5)]).float()
                        lockedvalues = still_not_locked * ( chk1 + chk2 )
                        chk1 = chk1* score_symmetric[0]
                        chk2 = chk2* score_symmetric[-1]
                        lockedvalues2 = still_not_locked * ( chk1 + chk2 )
                        still_not_locked = still_not_locked - lockedvalues
                    else:
                        lockedvalues2 = torch.zeros(explogits.shape[:2], device=self.device)
                        lockedvalues = lockedvalues2
                    scores = scores * (1- lockedvalues) + scr * still_not_locked + lockedvalues2
                # ##WARNING : Problem specific:
                out[:, 1::2] = scores
                return out
