# -*- coding: utf-8 -*-
"""Model factory. network_type -> network (see README for the mapping to the figures of the paper)."""
from ._EmbeddingModel import _EmbeddingModel
from .MULT import MULT
from .MULT11_BiQueryCrossmdl_queryMulLSTMnonlin import MULT11_BiQueryCrossmdl_queryMulLSTMnonlin
from .MULT012_WoWlstm import MULT012_WoWlstm
from .MULT14_MqCmWN_StandaloneWghtModal_NoMulDcsn import MULT14_MqCmWN_StandaloneWghtModal_NoMulDcsn
from .MULT17_MqCmWN_PostMultiDcsnAttntn import MULT17_MqCmWN_PostMultiDcsnAttntn
from .MULT17_MqCmWN_PostMultiDcsnAttntn1F import MULT17_MqCmWN_PostMultiDcsnAttntn1F

NETWORKS = {
    'multimodal-transformer': MULT,                                              # baseline MulT
    'MULT11_BiQueryCrossmdl_queryMulLSTMnonlin': MULT11_BiQueryCrossmdl_queryMulLSTMnonlin,  # baseline BQ-MulT
    'MULT012_WoWlstm': MULT012_WoWlstm,                                          # WoW-LSTM BQ-MulT
    'MULT14_MqCmWN_StandaloneWghtModal_NoMulDcsn': MULT14_MqCmWN_StandaloneWghtModal_NoMulDcsn,  # Fig. 1 / FR (stand-alone scalers)
    'MULT17_MqCmWN_PostMultiDcsnAttntn': MULT17_MqCmWN_PostMultiDcsnAttntn,      # Fig. 2 / DGMA
    'MULT17_MqCmWN_PostMultiDcsnAttntn1F': MULT17_MqCmWN_PostMultiDcsnAttntn1F,  # Fig. 4 / FDF
}


def setup(opt):
    print("network type: " + opt.network_type)
    if opt.network_type not in NETWORKS:
        raise Exception("model not supported: {}".format(opt.network_type))
    model = NETWORKS[opt.network_type]
    return _EmbeddingModel(opt, model)
