# -*- coding: utf-8 -*-
"""Small helpers (seeding, tensor cleaning).

Part of: Certainty-guided hybrid fusion for multimodal behavior classification.
"""
import torch
import random
import os
import numpy as np

def set_seed(params):
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(params.seed)
    os.environ['PYTHONHASHSEED'] = str(params.seed)
    np.random.seed(params.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(params.seed)
        torch.cuda.manual_seed_all(params.seed)
    else:
        torch.manual_seed(params.seed)


def to_one_hot(input_array):
    output = np.zeros((input_array.size, input_array.max()+1))
    output[np.arange(input_array.size),input_array] = 1
    return output

def powerset(s):
    x = len(s)
    masks = [1 << i for i in range(x)]
    for i in range(1 << x):
        yield [ss for mask, ss in zip(masks, s) if i & mask]

# Remove spurious values (nan, inf) of a given tensor
def clean_tensor(x):
    if not x.dtype == torch.float32:
        float_x = x.type(torch.float32)
        float_x[torch.isinf(float_x)] = 0
        float_x[torch.isnan(float_x)] = 0
        x = float_x.type(x.dtype)
    else:
        x[torch.isinf(x)] = 0
        x[torch.isnan(x)] = 0

def remove_unks_stopwords(input, return_indices=False):
    from nltk.corpus import stopwords
    sw= stopwords.words('english')
    indices = [[]]*len(input)
    if return_indices is False:
        for ii in range(len(input)):
            input[ii]= [word for word in input[ii] if word not in sw and word != 'UNK']
        return input
    else:
        for ii in range(len(input)):
            val= list(zip(*[(ij, word) for ij, word in enumerate(input[ii]) if word not in sw and word != 'UNK']))
            if len(val)!=0:
                indices[ii], input[ii] = val
            else:
                indices[ii], input[ii] = [], []
        return input, indices

################################################ Finding phrases ############################################3
def look_for_phrases(wordlist):
    if isinstance(wordlist[0], list):
        import itertools
        wordlist2 = list(itertools.chain(*wordlist))
    else:
        wordlist2= wordlist
    pairofwords = [itm0+'_'+itm1 for itm0, itm1 in zip(wordlist2[:-1], wordlist2[1:]) if itm0!='UNK' and itm1!='UNK' ]
    tripleofwords = [itm0+'_'+itm1+'_'+itm2 for itm0, itm1, itm2 in zip(wordlist2[:-2], wordlist2[1:-1], wordlist2[2:])  if itm0!='UNK' and itm1!='UNK' and itm2!='UNK' ]
    phrases3, counts3 = np.unique(tripleofwords, return_counts=True)
    phrases2, counts2 = np.unique(pairofwords, return_counts=True)
    phrases3 = phrases3[np.where(counts3>3)[0]]
    phrases2 = phrases2[np.where(counts2>3)[0]]
    # phrases, counts = phrases[cnt_sort_inds], counts[cnt_sort_inds]
    return [phrases3, phrases2]


def wordlist_to_phraselist_whereever_possible(wordlist, phrases, return_indices = False):
    wordlist2 = np.asarray(wordlist.copy())
    phrases3, phrases2 = phrases
    tripleofwords = np.asarray([itm0+'_'+itm1+'_'+itm2 for itm0, itm1, itm2 in zip(wordlist2[:-2], wordlist2[1:-1], wordlist2[2:]) ])
    pairofwords = np.asarray([itm0+'_'+itm1 for itm0, itm1 in zip(wordlist2[:-1], wordlist2[1:]) ])
    # 2ples
    tuplesfound = [itm in phrases2 for itm in pairofwords ]
    tuplesfoundindices = np.where(tuplesfound)[0]
    tuples_candidate = pairofwords[tuplesfoundindices]
    wordlist2[tuplesfoundindices] = tuples_candidate
    wordlist2[tuplesfoundindices+1] = tuples_candidate
    # 3ples
    triplesfound = [itm in phrases3 for itm in tripleofwords ]
    triplesfoundindices = np.where(triplesfound)[0]
    triples_candidate = tripleofwords[triplesfoundindices]
    wordlist2[triplesfoundindices] = triples_candidate
    wordlist2[triplesfoundindices+1] = triples_candidate
    wordlist2[triplesfoundindices+2] = triples_candidate

    return wordlist2
