#

# init model by loading weightings

__all__ = [
    "ModelLoaderConf", "ModelLoader"
]

import os
import torch
from safetensors.torch import load_file

from tqdm.auto import tqdm
from mylm.utils import Conf, zglob, zwarn, zlog
from mylm.utils_torch import is_local_main_process

class ModelLoaderConf(Conf):
    def __init__(self):
        pass

class ModelLoader:
    def __init__(self, conf: ModelLoaderConf = None, **kwargs):
        self.conf = ModelLoaderConf.direct_conf(conf=conf, **kwargs)
        conf = self.conf
        # --

    def load_model_weights(self, model, source: str):
        _weights_iter = self.get_weights_iterator(source)
        if hasattr(model, "load_weights"):
            getattr(model, "load_weights")(_weights_iter)
        else:
            ModelLoader.default_load_weights(model, _weights_iter)

    def get_weights_iterator(self, path: str):
        # get all filenames
        weight_files_st = zglob(os.path.join(path, "*.safetensors"))
        weight_files_pt = zglob(os.path.join(path, "*.pt"))
        if weight_files_st:  # prefer safetensors
            weight_files = weight_files_st
        elif weight_files_pt:
            weight_files = weight_files_pt
        else:
            raise FileNotFoundError(f"No valid weight files found in {path}")
        # iter
        _BAR_FORMAT = "{desc}: {percentage:3.0f}% Completed | {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]\n"
        for one_file in tqdm(weight_files, desc="Load checkpoints", disable=(not is_local_main_process()), bar_format=_BAR_FORMAT):
            if one_file.endswith(".safetensors"):
                result = load_file(one_file, device="cpu")
                for name, param in result.items():
                    yield name, param
            elif one_file.endswith(".pt"):
                state = torch.load(one_file, map_location="cpu")
                yield from state.items()
                del state
                torch.cuda.empty_cache()
        # --

    @staticmethod
    def default_load_weights(model, weights_iter):
        hit_set, miss_set, extra_set = set(), set(), set()
        params_dict = dict(model.named_parameters())
        miss_set.update(list(params_dict.keys()))
        for name, loaded_weight in weights_iter:
            extra_set.add(name)
            if name in miss_set:
                target_param = params_dict[name]
                weight_loader = getattr(target_param, "weight_loader", ModelLoader.default_weight_loader)
                loading_success = weight_loader(target_param, loaded_weight)
                if loading_success:
                    hit_set.add(name)
                    miss_set.remove(name)
                    extra_set.remove(name)
        # --
        zlog(f"After loading weights, we have HIT={len(hit_set)}, MISS={len(miss_set)}, EXTRA={len(extra_set)}")
        if miss_set or extra_set:
            zwarn(f"****** => We may have some problems when loading weights: miss={miss_set}, extra={extra_set}")
        # --

    @staticmethod
    def default_weight_loader(param, loaded_weight):
        with torch.no_grad():
            if param.numel() == 1 and loaded_weight.numel() == 1:
                param.data.fill_(loaded_weight.item())
                return True
            if param.size() != loaded_weight.size():
                zwarn(f"Mismatched weight sizes: {param.size()} vs {loaded_weight.size()}")
                return False
            param.data.copy_(loaded_weight)
            return True
