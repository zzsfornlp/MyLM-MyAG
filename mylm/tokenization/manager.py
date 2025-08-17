#

# the manager for tokenization

__all__ = [
    "TokenizationManagerConf", "TokenizationManager"
]

from typing import List
from mylm.utils import Conf, Configurable, zlog, zwarn, get_global_cache_dir

class TokenizationManagerConf(Conf):
    def __init__(self):
        self.toker_name = ''  # by default the same as model_name
        self.toker_load_kwargs = {}  # extra loading kwargs

@TokenizationManagerConf.conf_rd()
class TokenizationManager(Configurable):
    def __init__(self, conf: TokenizationManagerConf = None, **kwargs):
        super().__init__(conf, **kwargs)
        conf: TokenizationManagerConf = self.conf
        # --
        self.toker = self.load_toker(conf)  # load the tokenizer

    @staticmethod
    def load_toker(conf: TokenizationManagerConf = None, **kwargs):
        from transformers import AutoTokenizer
        _CLS_TOKER = AutoTokenizer
        # --
        if conf is None or kwargs:
            conf = TokenizationManagerConf.direct_conf(conf, copy=True, **kwargs)
        loading_kwargs = {"trust_remote_code": True}
        loading_kwargs.update(conf.toker_load_kwargs)
        toker = _CLS_TOKER.from_pretrained(conf.toker_name, **loading_kwargs)
        if toker.pad_token_id is None:  # add padding!
            toker.pad_token_id = toker.eos_token_id
            zwarn(f"Adding pad-token for toker: {toker.pad_token_id} = {toker.convert_ids_to_tokens([toker.pad_token_id])}")
        _pp = "\n".join(str(toker).split("\n")[:5]) + " ..."
        zlog(f"Load toker ({type(toker)}): {_pp}")
        return toker

    def __call__(self, *args, **kwargs):
        return self.toker(*args, **kwargs)

    def __getattr__(self, item):
        if hasattr(self.toker, item):
            return getattr(self.toker, item)
        raise AttributeError(f"No attribute of {item}")

