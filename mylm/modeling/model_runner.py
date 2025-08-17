#

# the model runner that directly contains and deal with the models (for one piece if TP)

__all__ = [
    "ModelRunnerConf", "ModelRunner"
]

from typing import List, Tuple
import numpy as np
import torch
from mylm.utils import Conf, Configurable, zlog, zwarn, get_global_cache_dir, ConfEntryChoices
from mylm.utils_torch import get_my_dtype, get_my_device, set_default_torch_dtype, BKConf, has_initialized, init_seed, get_gpu_memory, get_first_dtype, get_first_device, get_element_size, batch_2d, category_sample

from .model_loader import *
from .mem import *

class _GenerateConf(Conf):
    def __init__(self):
        self.temperature = 1.0  # temperature (0 means greedy)
        # self.top_k = 50  # not supported for now
        self.top_p = 1.0
        self.max_tokens = 512  # max (new) tokens to generate

class ModelRunnerConf(Conf):
    def __init__(self):
        # basic model
        self.model_name = 'meta-llama/Meta-Llama-3.1-8B'  # model's name; eg: gtp2-xl, meta-llama/Meta-Llama-3.1-8B, Qwen/Qwen2.5-7B-Instruct
        self.model_extra_config = {}  # updating extra configs of models
        self.model_nopre = False  # no loading pretrained weights
        self.tf_load_kwargs = {}  # extra kwargs for "from_pretrained ..."
        self.load_conf = ModelLoaderConf()  # special model loader
        self.use_loader = True  # otherwise use *.from_pretrained
        self.convert_mym = True  # change compatible ones to mym?
        self.utils_torch = BKConf()
        # loading specific
        self.auto_device_map = False  # use accelerator to auto_map (only used if not using load_conf!)
        self.model_init_device = ""
        self.model_init_dtype = ""
        # memory and cache
        self.use_mem_pool = True  # whether using mem pool (generally no use for training)
        self.mem_page_size = 16  # page size
        self.mem_max_slots = 0  # auto decide if <=0
        self.mem_fraction_static = 0.85  # allocate for KV pool until this fraction of total memory
        # for sampling
        self.gen = _GenerateConf()

@ModelRunnerConf.conf_rd()
class ModelRunner(Configurable):
    def __init__(self, conf: ModelRunnerConf, **kwargs):
        super().__init__(conf, **kwargs)
        conf: ModelRunnerConf = self.conf
        # --
        # init torch utils
        if not has_initialized():
            conf.utils_torch.init_utils_torch()
        # --
        # loading the model
        self.model = self.load_model(conf)
        # prepare kv pool
        self.kv_pool = self.init_memory_pool(self.model)

    # --
    # loading
    @staticmethod
    def load_config(conf: ModelRunnerConf = None, cls_config=None, **kwargs):
        from transformers import AutoConfig
        _CLS_CONFIG = cls_config if (cls_config is not None) else AutoConfig
        # --
        if conf is None or kwargs:
            conf = ModelRunnerConf.direct_conf(conf, copy=True, **kwargs)
        loading_kwargs = {}
        loading_kwargs.update(conf.tf_load_kwargs)
        config = _CLS_CONFIG.from_pretrained(conf.model_name, **loading_kwargs)
        if conf.convert_mym:  # change to MYM?
            if cls_config is None and config.model_type in ["llama", "mistral", "qwen2"]:
                from .models.mym import MymConfig  # simply load with mym-config
                return ModelRunner.load_config(conf, cls_config=MymConfig)
        zlog(f"Load config ({type(config)}): {config}")
        # --
        def _update_conf(_config, _model_extra_config):
            _update_confs = {}
            for k, v in _model_extra_config.items():
                if hasattr(_config, k):  # update configs
                    v_assign = Conf.typed_convert(v, getattr(_config, k))
                    _update_confs[k] = v_assign
                else:  # directly assign!
                    _update_confs[k] = v
            if _update_confs:
                zlog(f"Update pretrained-confs with {_update_confs}")
                for k, v in _update_confs.items():
                    setattr(_config, k, v)
        # --
        if conf.model_extra_config:
            _update_conf(config, conf.model_extra_config)
        # --
        return conf, config

    @staticmethod
    def load_model(conf: ModelRunnerConf = None, **kwargs):
        from .models import resolve_model_cls
        conf, config = ModelRunner.load_config(conf, **kwargs)
        model_cls = resolve_model_cls(config.model_type)  # get CLS
        # first obtain a model
        _dtype = get_my_dtype(conf.model_init_dtype)
        _device = get_my_device(conf.model_init_device)
        if conf.use_loader:  # use it!
            zlog("Using load_conf to init model")
            with set_default_torch_dtype(_dtype):
                with _device:
                    model = model_cls(config)  # init it
                    if not conf.model_nopre:
                        model_loader = ModelLoader(conf=conf.load_conf)
                        model_loader.load_model_weights(model, conf.model_name)
        else:
            zlog("Using from_pretrained to init model")
            loading_kwargs = {}
            loading_kwargs.update(conf.tf_load_kwargs)
            if conf.auto_device_map:
                if torch.cuda.is_available():
                    loading_kwargs['device_map'] = 'auto'
                else:  # all on cpu!
                    loading_kwargs['device_map'] = {'': 'cpu'}
            else:
                loading_kwargs['device_map'] = _device
            loading_kwargs['torch_dtype'] = _dtype
            model = model_cls.from_pretrained(conf.model_name, config=config, **loading_kwargs)
            if conf.model_nopre:  # simply re-init
                def _mark_uninit(_m): _m._is_hf_initialized = False
                model.apply(_mark_uninit)
                model.init_weights()
        # --
        model.eval()
        init_seed("seed1")
        zlog(f"*** Creating[no-pretrain={conf.model_nopre}] model: {model}")
        return model

    # --
    # memory pool

    def get_num_attn_heads(self, model):
        return model.config.num_attention_heads

    def get_num_key_value_heads(self, model):
        return model.config.num_key_value_heads

    def get_head_dim(self, model):
        return model.config.head_dim if hasattr(model.config, "head_dim") else (model.config.hidden_size // model.config.num_attention_heads)

    def init_memory_pool(self, model):
        conf: ModelRunnerConf = self.conf
        if not conf.use_mem_pool:  # no mem pool
            return None
        # --
        # decide the KV pool size
        free_gpu_memory, total_gpu_memory = get_gpu_memory()
        _dtype = get_first_dtype(model)  # note: simply the same as the model
        # todo(+N): some models might need other ways to get these sizes
        _layer = model.config.num_hidden_layers
        _num_key_value_heads = self.get_num_key_value_heads(model)
        _head_dim = self.get_head_dim(model)
        _shape = [2, conf.mem_page_size, _num_key_value_heads, _head_dim]  # 2(K/V) * page_size * H * D
        cell_size = np.prod(_shape) * _layer * get_element_size(_dtype)
        alloc_memory = free_gpu_memory - total_gpu_memory * (1 - conf.mem_fraction_static)
        max_slots = int(alloc_memory // cell_size)  # how many max tokens
        if conf.mem_max_slots > 0:
            max_slots = min(max_slots, conf.mem_max_slots)
        if max_slots <= 0:
            raise RuntimeError(f"Not enough GPU memory for any slots, free={free_gpu_memory} < cell={cell_size}")
        zlog(f"Trying to allocate KV pool with {max_slots} * {_layer} * {_shape}, alloc_memory={alloc_memory}, cell_size={cell_size} =>{max_slots}x{_layer}x{cell_size//_layer}")
        _misc_values = {"num_qo_heads": self.get_num_attn_heads(model), "num_kv_heads": _num_key_value_heads, "head_dim": _head_dim, "page_size": conf.mem_page_size}
        _kv_pool = MemoryPool(max_slots, _shape, keys=list(range(_layer)), dtype=_dtype, default_key=0, misc_values=_misc_values)
        return _kv_pool

    # --
    # execution (running) methods

    def get_pool_size(self):
        _kv_pool = self.kv_pool
        return (_kv_pool.num_slots, _kv_pool.slot_shape)

    def step_forward(self, input_ids: List[List[int]], mem_page_idxes: List[List[int]], mem_last_size: List[int], mem_current_start: List[Tuple[int, int]], sampling_params: List, forward_mode: str):
        conf: ModelRunnerConf = self.conf
        # --
        past_key_values = MemPoolCache(self.kv_pool, input_ids, mem_page_idxes, mem_last_size, mem_current_start, forward_mode)
        _device = get_first_device(self.model)
        if forward_mode == "prefill":
            assert len(input_ids) == 1, "For now, we only support prefilling with bs==1!"
            t_ids = torch.as_tensor(input_ids[0], dtype=torch.long, device=_device).unsqueeze(0)  # [bs, L]
            _res = self.model(t_ids, past_key_values=past_key_values)
        else:
            assert forward_mode == "decode", f"UNK forward_mode={forward_mode}"
            t_ids = torch.as_tensor(input_ids, dtype=torch.long, device=_device)  # [bs, 1]
            _res = self.model(t_ids, past_key_values=past_key_values)
        # --
        # sampling outputs
        t_logits = _res.logits[:, -1].float()  # [bs, V]
        _gen_conf = conf.gen
        sampling_kwargs0 = {"temp": [z["temperature"] for z in sampling_params], "top_p": [z["top_p"] for z in sampling_params]}
        sampling_kwargs = {}
        if any(z!=1 for z in sampling_kwargs0["temp"]):
            sampling_kwargs["temp"] = torch.as_tensor(sampling_kwargs0["temp"]).to(t_logits).unsqueeze(-1)
        if any((z>0 and z<1) for z in sampling_kwargs0["top_p"]):
            sampling_kwargs["top_p"] = torch.as_tensor(sampling_kwargs0["top_p"]).to(t_logits).unsqueeze(-1)
        # --
        sampling_ids = category_sample(t_logits, keepdim=False, **sampling_kwargs)
        return sampling_ids

# --
# testing with: python -mpdb -m mylm.modeling.model_runner
def testing_model_runner1():
    runner1 = ModelRunner(conf=None, mem_fraction_static=0.45, model_name="./Llama-3.1-8B-Instruct", utils_torch__my_device=0, utils_torch__my_dtype='bf16')
    runner2 = ModelRunner(conf=None, mem_fraction_static=0.9, model_name="./Llama-3.1-8B-Instruct", utils_torch__my_device=0, utils_torch__my_dtype='bf16', use_loader=False, convert_mym=False)
    ps1 = dict(runner1.model.named_parameters())
    ps2 = dict(runner2.model.named_parameters())
    assert set(ps1.keys()) == set(ps2.keys())
    for kk1, vv1 in ps1.items():
        vv2 = ps2[kk1]
        assert (vv1-vv2).abs().sum().item() == 0
    breakpoint()

def testing_model_runner():
    testing_model_runner1()

if __name__ == '__main__':
    testing_model_runner()
# --
# b mylm/modeling/model_runner:207, forward_mode=="decode"
