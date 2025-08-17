#

__all__ = [
    "MemPoolCache", "MyCache"
]

import os
from typing import Union, Optional, Dict, Any
from contextlib import contextmanager
from itertools import accumulate

import torch
from transformers.cache_utils import Cache, DynamicCache, HybridCache, DynamicLayer
from mylm.utils import zlog, zwarn, zwarn_once, ZDEBUG

class MemPoolCache(Cache):
    def __init__(self, kv_pool, input_ids, page_idxes, last_sizes, curr_starts, forward_mode):
        super().__init__(DynamicLayer)
        self.kv_pool = kv_pool
        _page_size = self.kv_pool.misc_values["page_size"]
        # self.past_lengths = [(len(_pis) * _page_size - (_page_size - _ls)) for _pis, _ls in zip(page_idxes, last_sizes)]  # debug: should use previous length!
        self.past_lengths = [(a*_page_size+b) for a,b in curr_starts]
        # --
        # if 1:
        #     zlog(f"DEBUG: len(input_ids)={[len(z) for z in input_ids]} len(page_idxes)={[len(z) for z in page_idxes]} last_sizes={last_sizes}")
        # --
        self.is_decode = (forward_mode == "decode")
        self.wrapper = None
        self.decode_page_posi = None
        if self.is_decode:
            self.wrapper = self._init_wrapper(page_idxes, last_sizes)
            assert all(len(z)==1 for z in input_ids), "Currently decoding only supports one-token inputs."
            # _use_decode_page_posi = int(os.getenv("_use_decode_page_posi", 1))  # for speed testing
            _use_decode_page_posi = 1
            if _use_decode_page_posi:
                _device = self.kv_pool.device
                _t_idx0 = torch.as_tensor([page_idxes[ii][zz[0]] for ii, zz in enumerate(curr_starts)], dtype=torch.long, device=_device)
                _t_idx1 = torch.as_tensor([z[1] for z in curr_starts], dtype=torch.long, device=_device)
                self.decode_page_posi = [_t_idx0, _t_idx1]
        # --
        self.input_ids = input_ids
        self.page_idxes = page_idxes
        self.last_sizes = last_sizes
        self.curr_starts = curr_starts
        # --

    def _init_wrapper(self, page_idxes, last_sizes):
        import flashinfer
        # pip install flashinfer-python -i https://flashinfer.ai/whl/cu118/torch2.4/
        _device = self.kv_pool.device
        _page_lengths = [len(z) for z in page_idxes]
        # setup a wrapper
        workspace_buffer = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, device=_device)
        # _wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(workspace_buffer, "NHD")  # NHD->(seq_len, num_heads, head_dim)
        _wrapper = flashinfer.decode.BatchDecodeWithPagedKVCacheWrapper(workspace_buffer, "NHD", use_tensor_cores=True)  # NHD->(seq_len, num_heads, head_dim)
        # plan
        plan_kwargs = {}
        kv_page_indptr = torch.as_tensor([0] + list(accumulate(_page_lengths)), dtype=torch.int32, device=_device)  # [bs+1]
        kv_page_indices = torch.as_tensor(sum(page_idxes, []), dtype=torch.int32, device=_device)  # [sum(pages)]
        kv_last_page_len = torch.as_tensor(last_sizes, dtype=torch.int32, device=_device)
        plan_kwargs.update(indptr=kv_page_indptr, indices=kv_page_indices, last_page_len=kv_last_page_len)
        plan_kwargs.update({k: self.kv_pool.misc_values.get(k) for k in ["num_qo_heads", "num_kv_heads", "head_dim", "page_size"]})
        plan_kwargs["q_data_type"] = self.kv_pool.dtype
        _wrapper.plan(**plan_kwargs)
        return _wrapper

    # update KV caches
    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs: Optional[Dict[str, Any]] = None):
        # inputs are [bs, H, L, D]
        _kv_tensor = self.kv_pool.get_buffer(layer_idx)  # [max_page, 2, page_size, num_kv_heads, head_dim]
        _page_size = _kv_tensor.shape[2]
        if self.decode_page_posi is not None:  # faster assignment!
            _t_idx0, _t_idx1 = self.decode_page_posi
            _kv_tensor[_t_idx0, 0, _t_idx1] = key_states.squeeze(2)  # [bs, H, D]
            _kv_tensor[_t_idx0, 1, _t_idx1] = value_states.squeeze(2)  # [bs, H, D]
        else:
            for _bidx, (start_inner_idx, start_inside_idx) in enumerate(self.curr_starts):  # TODO(+N): the current for-loop is costly!
                _page_idxes, _last_size = self.page_idxes[_bidx], self.last_sizes[_bidx]
                _curr_offset = 0
                while start_inner_idx < len(_page_idxes):
                    _slice_len = (_last_size if start_inner_idx == len(_page_idxes) - 1 else _page_size) - start_inside_idx  # one piece's size
                    # --
                    _kv_tensor[_page_idxes[start_inner_idx], 0, start_inside_idx:start_inside_idx+_slice_len] = key_states[_bidx, :, _curr_offset:_curr_offset+_slice_len].transpose(0, 1)  # [L, H, D]
                    _kv_tensor[_page_idxes[start_inner_idx], 1, start_inside_idx:start_inside_idx+_slice_len] = value_states[_bidx, :, _curr_offset:_curr_offset+_slice_len].transpose(0, 1)  # [L, H, D]
                    # --
                    start_inner_idx += 1
                    start_inside_idx = 0
                    _curr_offset += _slice_len
                assert _curr_offset == key_states.shape[2], "Internal errors: Shape mismatched"
        # note: simply return them for prefilling mode, for decoding, we will use a specific function for attention calculation!
        return key_states, value_states

    # return the full seq length!
    def get_seq_length(self, layer_idx: Optional[int] = 0):
        return torch.as_tensor(self.past_lengths, dtype=torch.long, device=self.kv_pool.device).unsqueeze(-1)  # [bs, 1]

    # --
    @property
    def can_do_attn_forward(self):
        return self.is_decode

    # attn forward
    def attn_forward(self, query_states, layer_idx: int):
        assert self.is_decode, "Currently no support for prefilling mode for this!"
        # inputs are [bs, H, L, D]
        q = query_states.squeeze(-2)  # [bs, H, D]
        kv_cache = self.kv_pool.get_buffer(layer_idx)
        output = self.wrapper.run(q, kv_cache)
        ret = output.unsqueeze(-2)  # [bs, H, 1, D]
        return ret, None

    def clone(self):
        zwarn_once("Simply return self for cloning a MemPoolCache!")
        return self  # simply return self

# note: adapted from DynamicCache
class MyCache(Cache):
    def __init__(self, kv_pool=None):
        super().__init__()
        self.kv_pool = kv_pool
        # if no kv_pool
        self.key_cache = {}  # layer_idx -> T
        self.value_cache = {}
        self.input_cache = {}  # input/mask/posi: [bs, L]
        # if has kv_pool
        # note: simply assume every layer has the same indexes and store things as python lists
        self.page_cache = []  # List[List[int]] page(mem-slot) indexes
        self.lps_cache = []  # List[int] (last page's size)
        # self.input_cache = {}  # input/mask: List[List[int]]
        # tmp values pre-prepared after new inputs
        self.current_tmp_values = {}
        # misc
        self._frozen = {"input": False, "states": False}  # no updating for (input, states)

    @contextmanager
    def with_frozen(self, frozen_input=True, frozen_states=True):
        _old_vals = self._frozen.copy()
        self._frozen = {"input": frozen_input, "states": frozen_states}
        try:
            yield None
        finally:
            self._frozen = _old_vals

    @property
    def use_kv_pool(self):
        return self.kv_pool is not None

    @property
    def t_mask(self):  # an usually one
        return self.input_cache.get("mask")

    @property
    def t_input(self):  # an usually one
        return self.input_cache.get("input")

    def get_inputs(self, keys):
        if isinstance(keys, str):
            return self.input_cache.get(keys)
        else:
            return [self.input_cache.get(k) for k in keys]

    # update inputs (and pre-allocate spaces for the KV caches if use_kv_pool)
    def update_inputs(self, dim=None, **kwargs):
        new_kvs = {}
        if dim is None:  # no concat, directly update
            new_kvs.update(kwargs)
        else:
            for k, v in kwargs:
                if k not in self.input_cache:
                    new_kvs[k] = v
                else:
                    new_kvs[k] = torch.cat([self.input_cache[k], v], dim=dim)
        # --
        if not self._frozen["input"]:  # real update
            self.input_cache.update(new_kvs)
        # --
        return new_kvs

    # update KV caches
    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs: Optional[Dict[str, Any]] = None):
        if self.use_kv_pool:
            pass
        else:
            new_key_cache, new_value_cache = {}, {}
            # --
            if layer_idx not in self.key_cache:
                new_key_cache[layer_idx] = key_states
            else:
                new_key_cache[layer_idx] = torch.cat([self.key_cache[layer_idx], key_states], dim=-2)
            if layer_idx not in self.value_cache:
                new_value_cache[layer_idx] = value_states
            else:
                new_value_cache[layer_idx] = torch.cat([self.value_cache[layer_idx], value_states], dim=-2)
            # --
            if not self._frozen["states"]:  # real update
                self.key_cache.update(new_key_cache)
                self.value_cache.update(new_value_cache)
            # --
            return new_key_cache[layer_idx], new_value_cache[layer_idx]

    # return the full seq length!
    def get_seq_length(self, layer_idx: Optional[int] = 0) -> int:
        return self.get_seq_size(-1)

    def get_max_length(self) -> Optional[int]:
        return None

    def get_seq_size(self, dim: int):
        if self.t_mask is None:
            return 0
        else:
            return self.t_mask.shape[dim]

    @classmethod
    def from_other_cache(cls, cache):
        if isinstance(cache, MyCache):
            ret = MyCache(kv_pool=cache.kv_pool)
            ret.key_cache = cache.key_cache.copy()
            ret.value_cache = cache.value_cache.copy()
            ret.page_cache = cache.page_cache.copy()
            ret.lps_cache = cache.lps_cache.copy()
            ret.input_cache = cache.input_cache.copy()
        else:
            ret = MyCache()
            if isinstance(cache, DynamicCache):  # note: input_cache missed!
                ret.key_cache = {i: v for i, v in enumerate(cache.key_cache)}
                ret.value_cache = {i: v for i, v in enumerate(cache.value_cache)}
            elif isinstance(cache, HybridCache):  # note: simply ignore things, this seems to be specific to gemma2!
                zwarn("Simply ignore the stuffs in HybridCache!!")
            elif isinstance(cache, tuple):
                cache0 = DynamicCache.from_legacy_cache(cache)
                ret = cls.from_other_cache(cache0)
            else:
                raise RuntimeError(f"UNK cache type {type(cache)}")
        return ret

    def clone(self):
        return self.__class__.from_other_cache(self)

    # reorder or simply repeat
    def reorder_cache(self, beam_idx: torch.LongTensor = None, repeats=None, dim=0):
        assert (beam_idx is None) != (repeats is None), "Nothing get specified!"
        for dd in [self.key_cache, self.value_cache, self.page_cache, self.lps_cache, self.input_cache]:
            if beam_idx is not None:
                new_dd = {kk: vv.index_select(dim, beam_idx.to(vv.device)) for kk, vv in dd.items()}
            else:
                new_dd = {kk: vv.repeat_interleave(repeats, dim=dim) for kk, vv in dd.items()}
            dd.update(new_dd)

    def expand_batch_size_as(self, t_input, dim=0):
        # cache_bs, new_bs = self.get_seq_size(dim), t_input.shape[dim]
        cache_bs = self.get_seq_size(dim)
        new_bs = t_input if isinstance(t_input, int) else t_input.shape[dim]
        if cache_bs > 0 and cache_bs != new_bs:
            assert new_bs > cache_bs and new_bs % cache_bs == 0, f"Bad sizes for batch expansion: {cache_bs} {new_bs}"
            # _reidx = sum([[z] * (new_bs // cache_bs) for z in range(cache_bs)], [])
            # t_reidx = torch.as_tensor(_reidx)
            # cached_vals.reorder_cache(t_reidx)  # reorder!
            self.reorder_cache(repeats=(new_bs//cache_bs), dim=dim)  # simply repeat!
