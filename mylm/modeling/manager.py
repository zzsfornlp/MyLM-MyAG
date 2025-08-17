#

# the modeling (inference) manager (centralized resource management for inference)

__all__ = [
    "ModelingManagerConf", "ModelingManager"
]

import os
from typing import List
import torch

from mylm.utils import Conf, Configurable, zwarn, zlog

from .model_runner import ModelRunnerConf, ModelRunner
from .mem import *

class ModelingManagerConf(Conf):
    def __init__(self):
        self.model_conf = ModelRunnerConf()
        self.tp_size = 1  # to support TP?

# resources allocated by one instance
class ResourceEntry:
    def __init__(self):
        self.page_idxes = []  # idxes for the memory pages
        self.last_size = -1  # last page's allocated size
        self.current_start = (0, 0)  # current piece's beginning idxes (page_inner_idx, begin_inside_idx)

@ModelingManagerConf.conf_rd()
class ModelingManager(Configurable):
    def __init__(self, conf: ModelingManagerConf, toker=None, **kwargs):
        super().__init__(conf, **kwargs)
        conf: ModelingManagerConf = self.conf
        # --
        self.model_runner: ModelRunner = None  # non-distributed runner
        self.model_runners: List[ModelRunner] = []  # distributed runners
        self.overall_kv_pool: MemoryPool = None  # we keep a centralized pool here!
        self.mem_page_size = -1  # page size
        self.resource_allocation_map = {}  # RID -> its allocated resources
        self.toker = toker
        # --
        self.init_model_runners()
        self.init_overall_kv_pool()
        # --

    # --
    # base ones

    @property
    def use_distributed_runners(self):
        return self.conf.tp_size > 1

    # init a shared global kv pool for all the runners
    def init_overall_kv_pool(self):
        num_slots, slot_shape = self._runner_get_pool_size()
        self.overall_kv_pool = MemoryPool(num_slots, slot_shape, no_actual_buffer=True)
        self.mem_page_size = self.conf.model_conf.mem_page_size

    # --
    # resource management

    def add_entry(self, rid: str):
        new_entry = ResourceEntry()
        new_entry.last_size = self.mem_page_size  # for convenience
        self.resource_allocation_map[rid] = new_entry

    def extend_entry(self, entry: ResourceEntry, one_input_ids):
        _pool = self.overall_kv_pool
        _page_size = self.mem_page_size
        if isinstance(one_input_ids, int):
            one_input_ids = [one_input_ids]
        extend_len = len(one_input_ids)
        # update (starting from a new one if the current page is already full)
        entry.current_start = (len(entry.page_idxes)-1, entry.last_size) if entry.last_size < _page_size else (len(entry.page_idxes), 0)
        # use up the remaining slots
        extend_len -= (_page_size - entry.last_size)  # filling in the first one
        if extend_len > 0:  # need new pages
            num_new_page = (extend_len + _page_size - 1) // _page_size  # allocate new pages
            new_page_idxes = _pool.malloc(num_new_page, return_flat=True)
            entry.page_idxes.extend(new_page_idxes)  # add new pages
            entry.last_size = extend_len - (_page_size * (num_new_page - 1))  # last page's size
        else:  # directly use the last page
            entry.last_size += len(one_input_ids)

    def release_entry(self, entry: ResourceEntry):
        self.overall_kv_pool.free(entry.page_idxes)  # free pages

    # --
    # forward

    def step_forward(self, reqs: List, input_ids: List[List[int]], forward_mode):
        conf: ModelingManagerConf = self.conf
        # get entries
        rids = [r.rid for r in reqs]
        if forward_mode == "prefill":  # add things in
            for rid in rids:  # init things if at the beginning
                if rid not in self.resource_allocation_map:
                    self.add_entry(rid)
        entries = [self.resource_allocation_map[rid] for rid in rids]  # must be there
        # extend entries
        for one_idx, one_entry in enumerate(entries):
            self.extend_entry(one_entry, input_ids[one_idx])  # extend the pages
        # prepare the inputs
        _final_sampling_params = [(conf.model_conf.gen.to_dict(store_type=False) | r.sampling_params) for r in reqs]
        _runner_input_kwargs = {"input_ids": input_ids, "mem_page_idxes": [z.page_idxes for z in entries], "mem_last_size": [z.last_size for z in entries], "mem_current_start": [z.current_start for z in entries], "sampling_params": _final_sampling_params, "forward_mode": forward_mode}
        next_token_ids = self._runner_step_forward(**_runner_input_kwargs).tolist()  # [bs]
        # for the outputs
        ret = []
        for bidx in range(len(rids)):
            one_next_token_id = next_token_ids[bidx]
            if one_next_token_id == self.toker.eos_token_id or len(reqs[bidx].output_ids) >= _final_sampling_params[bidx]["max_tokens"]:
                ret.append(None)  # stopping criteria
                # --
                _debug_check_end_req = int(os.getenv("_debug_check_end_req", 0))  # for debug sanity checking
                if _debug_check_end_req:
                    self._debug_check_end_req(reqs[bidx])  # debug: check kv cache
                # --
            else:
                ret.append(one_next_token_id)
        return ret

    def release_resources(self, req):
        # note: only releasing with the central pool would be enough!
        entry = self.resource_allocation_map[req.rid]
        self.release_entry(entry)
        del self.resource_allocation_map[req.rid]

    def describe_resources(self, return_dict=False):
        num_total_slots = self.overall_kv_pool.num_slots
        num_free_slots = self.overall_kv_pool.num_free_slots()
        if return_dict:
            return {"total": num_total_slots, "free": num_free_slots}
        else:
            return f"Total={num_total_slots}, Free={num_free_slots}, FreeRatio={num_free_slots/num_total_slots*100.:.2f}%"

    # --
    # with runners

    def init_model_runners(self):
        conf: ModelingManagerConf = self.conf
        if self.use_distributed_runners:
            raise NotImplementedError("To be implemented!")
        else:  # directly making a runner at the same process
            self.model_runner = conf.model_conf.make_node()

    def _runner_get_pool_size(self):
        if self.use_distributed_runners:
            raise NotImplementedError("To be implemented!")
        else:
            return self.model_runner.get_pool_size()

    def _runner_step_forward(self, **kwargs):
        if self.use_distributed_runners:
            raise NotImplementedError("To be implemented!")
        else:
            return self.model_runner.step_forward(**kwargs)

    # --
    # for debugging
    def _debug_check_end_req(self, req):  # note: somewhat there are still some relatively large differences, but nevertheless ...
        from mylm.utils_torch import get_first_device
        assert not self.use_distributed_runners, "We should debug with sync runner!"
        entry = self.resource_allocation_map[req.rid]
        _page_size = self.mem_page_size
        # --
        def _check_close(_x, _y):
            _diff_abs = (_x - _y).flatten().abs()
            _diff_rel = (_diff_abs / torch.maximum(_x.flatten().abs(), _y.flatten().abs()))
            _amax = _diff_abs.argmax()
            _ret = f"{_diff_abs[_amax].item():.4f}({_diff_rel[_amax].item():.4f})"
            return _ret
        # --
        # first forward with the full seq
        model = self.model_runner.model
        _device = get_first_device(model)
        full_seq = req.input_ids + req.output_ids
        _t_ids = torch.as_tensor(full_seq, dtype=torch.long, device=_device).unsqueeze(0)  # [1, L]
        _res = model(_t_ids, use_cache=True)
        _cache = _res.past_key_values
        # compare things
        _diffs = []
        for layer_idx in range(len(_cache.key_cache)):
            t_k, t_v = _cache.key_cache[layer_idx].squeeze(0).transpose(0, 1), _cache.value_cache[layer_idx].squeeze(0).transpose(0, 1)  # [1, H, L, D] -> [L, H, D]
            _kv_tensor = self.model_runner.kv_pool.get_buffer(layer_idx)  # [M, 2, Psize, H, D]
            _shape0 = [-1] + list(t_k.shape)[-2:]
            _len0 = (len(entry.page_idxes)-1) * _page_size + entry.last_size
            t_k0, t_v0 = _kv_tensor[entry.page_idxes, 0].view(_shape0)[:_len0], _kv_tensor[entry.page_idxes, 1].view(_shape0)[:_len0]
            _diffs.append(_check_close(t_k, t_k0))
            _diffs.append(_check_close(t_v, t_v0))
        zlog(f"Check finished req: _diffs={_diffs}")
        # --
