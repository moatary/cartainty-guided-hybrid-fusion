# -*- coding: utf-8 -*-
"""Reliability measures (Eq. 2 of the paper: max, max-mean, max-2nd max, max-min, std, top-k means) and the five fuzzy fidelity-measure groups (Table 1 / Fig. 4).

Part of: Certainty-guided hybrid fusion for multimodal behavior classification.
"""
import torch
from scipy.sparse import csr_matrix
import numpy as np

def tsoftmax(x):
    return torch.softmax(x,dim=-1)

def tIdenticalFunc(x):
    return x


def fmax(x):
    return torch.max(x, dim=-1).values


def fmaxminusmean(x):
    sorted, _ = torch.sort(x, dim=-1)
    if len(sorted.shape)==2:
        return sorted[:,-1]- torch.mean(sorted[:,:-1], dim=-1)
    else:
        return sorted[:,:,-1]- torch.mean(sorted[:,:,:-1], dim=-1)


def fmaxminuslastmax(x):
    if len(x.shape)==2:
        args = torch.argmax(x, dim=-1)
        cols = args.tolist()
        rows = list(range(len(cols)))
        return torch.max(x, dim=-1).values - torch.max( x - torch.tensor(csr_matrix(([1.0] * len(cols), (rows, cols)), shape=x.shape).toarray(), device=x.device).float(), dim=-1).values
    if len(x.shape)==3:
        xx = torch.reshape(x,(-1, x.shape[-1]))  # torch.tensorx.data.numpy().reshape((-1, x.shape[-1]))
        args = torch.argmax(xx, dim=-1)
        cols = args.tolist()
        rows = list(range(len(cols)))
        return torch.max(x, dim=-1).values - torch.max( x - torch.tensor(csr_matrix(([1.0] * len(cols), (rows, cols)), shape=(x.shape[0]*x.shape[1], x.shape[2]) ).toarray().reshape(x.shape), device=x.device).float(), dim=-1).values

#     sorted, _ = torch.sort(x, dim=-1)


def fmeanoftopvalues(x, section= 0.25):
    sorted, _ = torch.sort(x, dim=-1)
    if len(sorted.shape)==2:
        meanoftopvalues = torch.mean(sorted[:,-int(section*sorted.shape[-1]):], dim=-1)
    else:
        meanoftopvalues = torch.mean(sorted[:, :, -int(section * sorted.shape[-1]):], dim=-1)
    return meanoftopvalues

def fmeanoftopvaluesminusremnant(x, section= 0.25):
    sorted, _ = torch.sort(x, dim=-1)
    if len(sorted.shape)==2:
        meanoftopvalues = torch.mean(sorted[:,-int(section*sorted.shape[-1]):], dim=-1)
        meanofremnant = torch.mean(sorted[:,:-int(section*sorted.shape[-1])], dim=-1)
    else:
        meanoftopvalues = torch.mean(sorted[:, :, -int(section * sorted.shape[-1]):], dim=-1)
        meanofremnant = torch.mean(sorted[:, :, :-int(section * sorted.shape[-1])], dim=-1)
    return meanoftopvalues - meanofremnant


def fmaxminusmin(x):
    return torch.max(x, dim=-1).values - torch.min(x, dim=-1).values


def fstd(x):
    return torch.std(x, dim=-1)

################################ Fuzzy functions membership_value_returner ######################

def fzzy_grp1_maxprobintensity(explogits, decisions_indices ):
    # -1:1
    mtx= explogits.view(-1,explogits.shape[-1])
    mx= torch.max(torch.abs(mtx), dim=-1)
    _i=mx.indices
    mtxx = mtx[ [list(range(len(_i))) , _i] ]
    return mtxx.view(*explogits.shape[:2])


def fzzy_grp2_posmodalitypercentage(explogits, decisions_indices):
    # 0:1
    return torch.sum(explogits>0.0, dim=-1).float() / explogits.shape[-1]


def fzzy_grp3_3modalprobintensity(explogits, decisions_indices):
    # -1:1
    modal3= np.where(np.array(decisions_indices)==6)[0].tolist()
    mtx = explogits.view(-1, explogits.shape[-1])
    mx= torch.max(torch.abs(mtx[:,modal3]), dim=-1)
    _i=mx.indices
    mtxx = mtx[ [list(range(len(_i))) , _i] ]
    return mtxx.view(*explogits.shape[:2])


def fzzy_grp4_modalsclosenessmetric_maxminusmin(explogits, decisions_indices):
    # 0:2
    return torch.max(explogits, dim=-1).values - torch.min(explogits, dim=-1).values

def fzzy_grp4_modalsclosenessmetric_maxminuslastmax(explogits, decisions_indices):
    # 0:2
    xx = torch.reshape(explogits, (-1, explogits.shape[-1]))
    args = torch.argmax(xx, dim=-1)
    cols = args.tolist()
    rows = list(range(len(cols)))
    return torch.max(explogits, dim=-1).values - torch.max(explogits - torch.tensor(csr_matrix(([1.0] * len(cols), (rows, cols)), shape=(explogits.shape[0] * explogits.shape[1], explogits.shape[2])).toarray().reshape(explogits.shape), device=explogits.device).float(), dim=-1).values

def fzzy_grp4_modalsclosenessmetric_maxminusmean(explogits, decisions_indices):
    # 0:2
    return torch.max(explogits, dim=-1).values - torch.mean(explogits, dim=-1)

def fzzy_grp4_modalsclosenessmetric_std(explogits, decisions_indices):
    # 0:1
    return torch.std(explogits, dim=-1) / (1e-10+ torch.mean(torch.abs(explogits), dim=-1))


def fzzy_grp5_labelsaliency_valueminusmax_aom(explogits, decisions_indices):
    # -2 to 2
    # aom : average over modalities
    metr = explogits - torch.max(explogits, dim=-2, keepdim=True).values.repeat(1,explogits.shape[-2],1)
    return torch.mean(metr, dim=-1)

def fzzy_grp5_labelsaliency_valueminusmax_mom(explogits, decisions_indices):
    # -2 to 2
    # mom : max over modalities
    metr = explogits - torch.max(explogits, dim=-2, keepdim=True).values.repeat(1,explogits.shape[-2],1)
    return torch.max(metr, dim=-1).values

def fzzy_grp5_labelsaliency_valueminusmin_aom(explogits, decisions_indices):
    # -2 to 2
    # aom : average over modalities
    metr = explogits - torch.min(explogits, dim=-2, keepdim=True).values.repeat(1,explogits.shape[-2],1)
    return torch.mean(metr, dim=-1)

def fzzy_grp5_labelsaliency_valueminusmin_mom(explogits, decisions_indices):
    # -2 to 2
    # mom : max over modalities
    metr = explogits - torch.min(explogits, dim=-2, keepdim=True).values.repeat(1,explogits.shape[-2],1)
    return torch.max(metr, dim=-1).values

def fzzy_grp5_labelsaliency_valueminusmean_aom(explogits, decisions_indices):
    # -2 to 2
    # aom : average over modalities
    metr = explogits - (torch.sum(explogits, dim=-2, keepdim=True).repeat(1,explogits.shape[-2],1) - explogits) / (1+ explogits.shape[-2])
    return torch.mean(metr, dim=-1)

def fzzy_grp5_labelsaliency_valueminusmean_mom(explogits, decisions_indices):
    # -2 to 2
    # mom : max over modalities
    metr = explogits - (torch.sum(explogits, dim=-2, keepdim=True).repeat(1,explogits.shape[-2],1) - explogits) / (1+ explogits.shape[-2])
    return torch.max(metr, dim=-1).values


def fzzy_grp6_2modalprobintensity(explogits, decisions_indices):
    # -1:1
    modal3= np.where( (np.array(decisions_indices)>2) * (np.array(decisions_indices)<6) )[0].tolist()
    mtx = explogits.view(-1, explogits.shape[-1])
    mx = torch.max(torch.abs(mtx[:, modal3]), dim=-1)
    _i = mx.indices
    mtxx = mtx[[list(range(len(_i))), _i]]
    return mtxx.view(*explogits.shape[:2])

def fzzy_grp7_1modalprobintensity(explogits, decisions_indices):
    # -1:1
    modal3= np.where( (np.array(decisions_indices)>-1) * (np.array(decisions_indices)<3) )[0].tolist()
    mtx = explogits.view(-1, explogits.shape[-1])
    mx = torch.max(torch.abs(mtx[:, modal3]), dim=-1)
    _i = mx.indices
    mtxx = mtx[[list(range(len(_i))), _i]]
    return mtxx.view(*explogits.shape[:2])
