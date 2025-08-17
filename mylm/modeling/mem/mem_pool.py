#

# an abstract memory pool

__all__ = [
    "MemoryPool"
]

from typing import Union
import torch
from mylm.utils import zlog
from mylm.utils_torch import get_my_device, get_my_dtype, get_element_size

# --
# a simple memory pool

class MemoryPool:
    def __init__(self, num_slots: int, slot_shape: Union[int, list[int]], keys=("", ), dtype=None, device=None, default_key="", no_actual_buffer=False, misc_values=None):
        self.num_slots = num_slots
        self.slot_shape = [slot_shape] if isinstance(slot_shape, int) else [int(z) for z in slot_shape]
        self.dtype = get_my_dtype(dtype)
        self.device = get_my_device(device)
        self.keys = list(keys) if isinstance(keys, (list, tuple)) else [keys]
        assert default_key is not None and default_key in self.keys, f"Error: {default_key} is None or not inside any of the keys ({keys})!"
        self.default_key = default_key
        self.misc_values = misc_values if misc_values else {}
        # --
        # allocating
        self._buffers = {}  # key -> Tensor
        self._free_slots = {}  # key -> List[(L, R), ...]
        self._create(no_actual_buffer=no_actual_buffer)
        if no_actual_buffer:
            zlog(f"Create memory_pool manager with {num_slots} x {slot_shape} with keys={self.keys}")
        else:
            _str_shapes = [f"{k}->{v.shape}(size={torch.numel(v)*get_element_size(self.dtype)})" for k, v in self._buffers.items()]
            zlog(f"Create memory_pool with: {_str_shapes} | total = {sum(torch.numel(v)*get_element_size(self.dtype) for v in self._buffers.values())}")
        # --

    # --
    # as buffering

    def __del__(self):
        self._delete()

    def _delete(self):
        del self._buffers
        self._buffers = {}
        self._free_slots = {}

    def _create(self, no_actual_buffer: bool):
        self._delete()
        if no_actual_buffer:
            self._buffers = None  # no actual allocation of buffers
            self._free_slots = {k: [(0, self.num_slots)] for k in self.keys}
        else:
            self._buffers = {k: torch.empty([self.num_slots]+self.slot_shape, dtype=self.dtype, device=self.device) for k in self.keys}
            self._free_slots = {k: [(0, len(self._buffers[k]))] for k in self.keys}

    def get_buffer(self, key=None):
        key = self.default_key if key is None else key
        ret = self._buffers[key]
        return ret

    def get(self, t_idx, key=None):
        key = self.default_key if key is None else key
        _buffer = self.get_buffer(key)
        ret = _buffer[t_idx]
        return ret

    def put(self, t_idx, t_val, key=None):
        key = self.default_key if key is None else key
        _buffer = self.get_buffer(key)
        if t_val.dtype != self.dtype:
            t_val = t_val.to(self.dtype)
        _buffer[t_idx] = t_val

    # --
    # as memory manager

    def num_free_slots(self, mode='total', key=None):
        key = self.default_key if key is None else key
        _free_slots = self._free_slots[key]
        if mode == 'total':
            ret = sum((b-a) for a, b in _free_slots)
        elif mode == 'max':  # maximum continuous
            ret = max([(b-a) for a, b in _free_slots], default=-1)
        else:
            raise ValueError(f"UNK mode {mode}")
        return ret

    # allocate slots (no need to be continuous)
    def malloc(self, need_size: int, key=None, return_flat=False, continuous=False):
        key = self.default_key if key is None else key
        _free_slots = self._free_slots[key]
        ret = []
        remaining_need_size = need_size
        # --
        _new_free_slots = []
        for _one_slot_idx, _one_slot in enumerate(_free_slots):
            L, R = _one_slot  # [start, end)
            one_size = R - L
            # alloc within the current span
            alloc_size = 0
            if continuous:  # if we need a continuous span
                if one_size >= remaining_need_size:
                    alloc_size = remaining_need_size
            else:
                alloc_size = min(one_size, remaining_need_size)
            if alloc_size > 0:  # actually allocated
                ret.append([L, L+alloc_size])
            if L+alloc_size < R:  # if there is still remaining
                _new_free_slots.append([L+alloc_size, R])
            remaining_need_size -= alloc_size
            if remaining_need_size <= 0:
                _new_free_slots.extend(_free_slots[_one_slot_idx+1:])  # add the remaining ones
                break
        # --
        if remaining_need_size > 0:  # memory not enough
            return None
        else:
            self._free_slots[key] = _new_free_slots  # allocate successful
            if return_flat:  # change return to a flattened list of index rather than spans
                ret = sum([list(range(a, b)) for a, b in ret], [])
            return ret
        # --

    # free slots
    def free(self, free_index, key=None):
        key = self.default_key if key is None else key
        # _buffer, _free_slots = self._buffers[key], self._free_slots[key]
        _free_slots = self._free_slots[key]
        # convert everything into spans
        if isinstance(free_index, int):  # note: for spans, they MUST be nested inside a list
            free_index = [free_index]
        # merge two sorted list: the two indexes MUST be sorted!
        _free_slots0 = list(reversed(_free_slots))
        _free_slots1 = [((z, z+1) if isinstance(z, int) else z) for z in reversed(free_index)]
        _merged_slots = []
        while _free_slots0 or _free_slots1:  # stop if both empty!
            _slot0 = _free_slots0[-1] if _free_slots0 else None
            _slot1 = _free_slots1[-1] if _free_slots1 else None
            _select0 = int(_slot1 is None or _slot0[0] < _slot1[0])  # slot0 first
            if _select0:
                _slot = _free_slots0.pop()
            else:
                _slot = _free_slots1.pop()
            if len(_merged_slots) <= 0 or (_slot[0] > _merged_slots[-1][1]):
                _merged_slots.append([_slot[0], _slot[1]])  # directly append non continuous one
            else:
                assert _slot[0] == _merged_slots[-1][1], f"Bad slot idx to merge: new_slot={_slot}, old_slot={_merged_slots[-1]}"
                _merged_slots[-1] = [_merged_slots[-1][0], _slot[1]]  # add to the previous one
        # finished!
        self._free_slots[key] = _merged_slots

# --

def test_mem_pool():
    import numpy as np
    NUM_SLOTS = 3000
    MAX_ONE_SIZE = 1000
    pool = MemoryPool(NUM_SLOTS, 2)
    full_size = pool.num_free_slots()
    _gen = np.random.RandomState(1377)
    # --
    allocated_ones = []
    # --
    def _check_states():
        zlog(f"ALLOC={allocated_ones}, POOL={pool._free_slots}")
        assert pool.num_free_slots() + sum([(1 if isinstance(z2, int) else (z2[1]-z2[0])) for z in allocated_ones for z2 in z]) == full_size
    # --
    for op_idx in range(100):
        do_free = False
        if len(allocated_ones) > 0:
            do_free = (_gen.random()>0.5)
        if do_free:  # free
            free_idx = _gen.choice(len(allocated_ones))
            pool.free(allocated_ones[free_idx])
            zlog(f"OP[{op_idx}]: free {allocated_ones[free_idx]}")
            allocated_ones = allocated_ones[:free_idx] + allocated_ones[free_idx+1:]
        else:  # alloc
            alloc_size = _gen.randint(1, MAX_ONE_SIZE)
            new_one = pool.malloc(alloc_size, return_flat=(_gen.random()>0.5), continuous=(_gen.random()>0.5))
            if new_one is not None:
                allocated_ones.append(new_one)
            zlog(f"OP[{op_idx}]: alloc {allocated_ones}")
        _check_states()
    while allocated_ones:
        one = allocated_ones.pop()
        zlog(f"OP[FINAL]: free {one}")
        pool.free(one)
        _check_states()
    # --

# --
# python -mpdb -m mylm.modeling.mem.mem_pool
if __name__ == '__main__':
    test_mem_pool()
