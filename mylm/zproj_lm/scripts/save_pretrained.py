#

# save pretrained files

from mylm.utils import Conf, init_everything, zopen_withwrapper, Timer, zlog, ZHelper, default_json_serializer, zwarn, ZObject
from mylm.modeling import ModelRunnerConf, ModelRunner
from mylm.tokenization import TokenizationManager
from mylm.utils_torch import load_my_checkpoint

class MainConf(Conf):
    def __init__(self):
        self.model_runner = ModelRunnerConf()
        self.input_dir = ""
        self.output_dir = ""

def main():
    conf: MainConf = init_everything(MainConf())
    # --
    model_runner = ModelRunner(conf.model_runner)
    # --
    assert conf.input_dir and conf.output_dir
    load_my_checkpoint(conf.input_dir, model_runner.model)
    toker = TokenizationManager(toker_name=conf.model_runner.model_name)
    zlog(f"Save to {conf.output_dir}")
    # breakpoint()
    toker.save_pretrained(conf.output_dir)
    model_runner.model.save_pretrained(conf.output_dir)
    # --

# python -mpdb -m mylm.zproj_lm.scripts.save_pretrained model_init_dtype:bf16 model_name:??? input_dir:??? output_dir:???
if __name__ == '__main__':
    main()
