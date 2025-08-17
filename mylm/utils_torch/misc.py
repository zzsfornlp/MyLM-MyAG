#

# misc helper functions

import torch
from torch.nn import functional as F
import numpy as np

def batch_2d(inputs, pad_val, max_len=None, dtype=None, ret_mask=False, ret_tensor=False, pad_left=False):
    bs = len(inputs)
    # if max_len is None:
    #     max_len = max((len(z) for z in inputs), default=1)
    _actual_max_len = max((len(z) for z in inputs), default=1)
    max_len = _actual_max_len if max_len is None else min(max_len, _actual_max_len)
    if dtype is None:  # guess dtype
        if isinstance(pad_val, int):
            dtype = np.int64
        elif isinstance(pad_val, float):
            dtype = np.float32
    arr = np.full([bs, max_len], pad_val, dtype=dtype)
    if ret_mask:
        arr_m = np.zeros([bs, max_len], dtype=np.int64)
    else:
        arr_m = None
    for ii, vv in enumerate(inputs):
        _ll = min(len(vv), max_len)
        if pad_left:
            arr[ii, -_ll:] = vv[:_ll]
            if ret_mask:
                arr_m[ii, -_ll:] = 1.
        else:
            arr[ii, :_ll] = vv[:_ll]
            if ret_mask:
                arr_m[ii, :_ll] = 1.
    if ret_tensor:
        import torch
        return torch.as_tensor(arr), torch.as_tensor(arr_m) if ret_mask else None
    else:
        return arr, arr_m
    # --

# sampling 1 with gumble
# argmax(logprob + -log(-log(Unif[0,1]))), return selected idx
def category_sample(logprob, dim=-1, keepdim=True, eps=1e-8, top_k=None, top_p=None, temp=None):
    filter_value = float('-inf')
    if temp is not None:  # temp=0 means greedy
        if isinstance(temp, float):
            if temp > 0:
                logprob = logprob / temp
        else:
            logprob = torch.where((temp > 0), logprob / temp, logprob)
    if top_k is not None:
        assert isinstance(top_k, int), "Currently only support INT top_k"
        logprob = logprob.clone()  # clone it to modify inplace
        top_k = min(top_k, logprob.size(dim))  # Safety check
        indices_to_remove = logprob < (logprob.topk(top_k, dim=dim)[0].narrow(dim, -1, 1))
        logprob[indices_to_remove] = filter_value
    if top_p is not None:
        logprob = logprob.clone()  # clone it to modify inplace
        sorted_logits, sorted_indices = logprob.sort(dim=dim, descending=True)
        cumulative_probs = sorted_logits.softmax(dim).cumsum(dim)
        idx_boundary = (cumulative_probs <= top_p).long().sum(dim, keepdims=True)  # [..., 1, ...]
        idx_boundary.clamp_(max=logprob.size(dim)-1)
        value_boundary = sorted_logits.gather(dim, idx_boundary)
        logprob[logprob<value_boundary] = filter_value  # filter out the smaller values
    # --
    if isinstance(temp, float) and temp == 0.:  # full greedy
        _, I = logprob.max(dim, keepdim=keepdim)
    else:
        G = torch.rand_like(logprob)
        X = logprob - (-(G+eps).log() + eps).log()
        X2 = torch.where(temp==0, logprob, X)
        _, I = X2.max(dim, keepdim=keepdim)
    return I
