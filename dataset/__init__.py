# -*- coding: utf-8 -*-
"""Dataset factory (IEMOCAP only in this release; CMU-MOSI/MOSEI readers are in the original repository)."""


def setup(opt):
    if opt.dataset_name.lower() == 'iemocap':
        from dataset.iemocap_reader import IEMOCAPReader as MMDataReader
    else:
        raise ValueError('only iemocap is included in this release, got: %s' % opt.dataset_name)
    return MMDataReader(opt)
