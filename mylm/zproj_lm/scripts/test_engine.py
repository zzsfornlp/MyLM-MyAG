#

# testing the inference engine

import time
from tqdm.auto import tqdm
import numpy as np
import torch

from mylm.inference import MyInferenceEngineConf
from mylm.tokenization import TokenizationManager
from mylm.modeling import ModelRunner
from mylm.utils import Conf, init_everything, ZHelper, Random, zlog, zopen, default_json_serializer, zglob1
from mylm.utils_torch import get_first_device, get_my_device

class MainConf(Conf):
    def __init__(self):
        self.testing_mod = "mine"  # using mine/hf/vllm/...
        self.engine = MyInferenceEngineConf()
        self.input_path = ""
        self.input_save_path = ""
        self.output_path = ""
        # --
        # testing cases
        self.inst_num = 500
        self.inst_size = [1024, 2048]  # a rough amount in tokens
        # --

def make_data(conf: MainConf):
    from .make_fake_data import EXAMPLE_TEXTS
    _gen = Random.get_np_generator(seed=1377)
    words = EXAMPLE_TEXTS["wiki"].split()
    ret = []
    for iidx in range(conf.inst_num):
        _target_num_words = int(_gen.randint(conf.inst_size[0], conf.inst_size[1]) * 0.75)  # around 75(word) ~ 100(tokens)
        _start = int(_gen.randint(0, len(words)-_target_num_words))  # sample a piece
        inst = {"idx": iidx, "text": " ".join(words[_start:_start+_target_num_words])}
        ret.append(inst)
    return ret

# --
def main():
    conf: MainConf = init_everything(MainConf(), add_nn=False)
    _model_conf = conf.engine.model.model_conf
    file = zglob1(conf.input_path) if conf.input_path else ""
    toker = TokenizationManager(toker_name=_model_conf.model_name)
    # --
    results = {}
    sampling_params = dict(temperature=0., top_p=_model_conf.gen.top_p, max_tokens=_model_conf.gen.max_tokens)
    sampling_params_hf = dict(do_sample=False, top_p=_model_conf.gen.top_p, max_new_tokens=_model_conf.gen.max_tokens)
    with torch.inference_mode():
        one_res = {"input_tokens": 0, "output_tokens": 0}
        t0 = time.perf_counter()
        one_insts = default_json_serializer.load_list(file) if file else make_data(conf)
        if conf.input_save_path:
            default_json_serializer.save_iter(one_insts, conf.input_save_path)
        one_inputs = [z["text"] for z in one_insts]
        if conf.testing_mod == "mine":
            engine = conf.engine.make_node()
            _res = engine.generate(one_inputs, sampling_params)
            one_res["input_tokens"] += sum(len(z.input_ids) for z in _res)
            one_res["output_tokens"] += sum(len(z.output_ids) for z in _res)
            _outputs = [z.output_ids for z in _res]
        elif conf.testing_mod == "hf":
            # model = ModelRunner.load_model(_model_conf)
            model_runner = ModelRunner(_model_conf, use_mem_pool=False, use_loader=False, convert_mym=False)
            model = model_runner.model
            _input_ids = toker(one_inputs)["input_ids"]
            _outputs = []
            _device = get_first_device(model)
            for _one_input_ids in tqdm(_input_ids):  # bs=1
                _one_out = model.generate(torch.as_tensor(_one_input_ids).long().to(_device).unsqueeze(0), **sampling_params_hf)
                _cont = _one_out[0, len(_one_input_ids):].tolist()
                _outputs.append(_cont)
                one_res["input_tokens"] += len(_one_input_ids)
                one_res["output_tokens"] += len(_cont)
        elif conf.testing_mod == "vllm":
            from vllm import LLM, SamplingParams
            _sp = SamplingParams(**sampling_params)
            _dtype = {'': 'auto', 'bf16': 'bfloat16', 'fp16': 'float16'}[_model_conf.utils_torch.my_dtype]
            llm = LLM(model=_model_conf.model_name, enforce_eager=True, dtype=_dtype)  # enforce_eager to disable graph capturing for reasonable comparisons
            _res = llm.generate(one_inputs, _sp)
            _outputs = []
            for _one_out in _res:
                _outputs.append(_one_out.outputs[0].token_ids)
                one_res["input_tokens"] += len(_one_out.prompt_token_ids)
                one_res["output_tokens"] += len(_outputs[-1])
        _time = time.perf_counter() - t0
        one_res.update({"time": _time, "S/INST": _time/len(one_insts), "INPUT/S": one_res["input_tokens"]/_time, "OUTPUT/S": one_res["output_tokens"]/_time})
        results[file] = one_res
        # --
        # for easier debugging
        if conf.output_path:
            for _this_inst, _this_out in zip(one_insts, _outputs):
                _this_inst['output_ids'] = [f"{z} ({toker.decode([z])})" for z in _this_out]
            default_json_serializer.to_file(one_insts, conf.output_path, indent=2)
        # --
    # --
    zlog(f"Final results = {results}")
    # --

# --
# python3 -mpdb -m mylm.zproj_lm.scripts.test_engine
if __name__ == '__main__':
    main()

"""
# -- speed testing
COMMON_CMD="python3 -m mylm.zproj_lm.scripts.test_engine model_name:../../2410critic/_orig_runs/Llama-3.1-8B-Instruct my_device:0 my_dtype:fp16 max_tokens:128"
_use_decode_page_posi=0 ${COMMON_CMD} testing_mod:mine output_path:out.mine2.json
${COMMON_CMD} testing_mod:mine output_path:out.mine.json
${COMMON_CMD} testing_mod:vllm output_path:out.vllm.json
# --
# testing_mod:hf output_path:out.hf.json # {'input_tokens': 802595, 'output_tokens': 64000, 'time': 1886.2627815911546, 'S/INST': 3.772525563182309, 'INPUT/S': 425.4947973489526, 'OUTPUT/S': 33.92952489154925}
# testing_mod:mine2 output_path:out.mine2.json # {'input_tokens': 802595, 'output_tokens': 64000, 'time': 199.23969967197627, 'S/INST': 0.39847939934395255, 'INPUT/S': 4028.2885455126375, 'OUTPUT/S': 321.2211226244978}
# testing_mod:mine output_path:out.mine.json # {'input_tokens': 802595, 'output_tokens': 64000, 'time': 134.50316623412073, 'S/INST': 0.26900633246824146, 'INPUT/S': 5967.108600276191, 'OUTPUT/S': 475.82522993250177}
# testing_mod:vllm output_path:out.vllm.json # {'input_tokens': 802595, 'output_tokens': 64000, 'time': 108.29610719205812, 'S/INST': 0.21659221438411624, 'INPUT/S': 7411.115882278529, 'OUTPUT/S': 590.972304170629}
# -- correctness testing 
# -- with "inst_num:20 input_path:_in4.jsonl": seems only a tiny difference between two out-tokens at one step (influencing the argmax)
# b /root/.conda/envs/myenv/lib/python3.10/site-packages/transformers/generation/utils.py:3262, next_tokens.flatten().tolist()[0]==2077
"""

"""
# new testing (0.5B on one A4000 GPU)
python3 -m mylm.zproj_lm.scripts.test_engine model_name:./Qwen2.5-0.5B my_device:0 my_dtype:bf16 max_tokens:128
# testing_mod:hf output_path:out.hf.json inst_num:10 # ~2.9s/it
# testing_mod:vllm output_path:out.vllm.json # {'input_tokens': 867917, 'output_tokens': 64000, 'time': 39.45500147999701, 'S/INST': 0.07891000295999402, 'INPUT/S': 21997.642059144735, 'OUTPUT/S': 1622.1010670205367}
# testing_mod:mine output_path:out.mine.json max_running_requests:256 # {'input_tokens': 867917, 'output_tokens': 64000, 'time': 84.30233851200319, 'S/INST': 0.1686046770240064, 'INPUT/S': 10295.289731214558, 'OUTPUT/S': 759.1722973484005}
"""
