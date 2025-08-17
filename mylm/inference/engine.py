#

# main engine

__all__ = [
    "MyInferenceEngine", "MyInferenceEngineConf"
]

import time
from mylm.tokenization import TokenizationManagerConf, TokenizationManager
from mylm.modeling import ModelRunnerConf, ModelRunner, ModelingManagerConf, ModelingManager
from mylm.utils import Conf, Configurable, zwarn, zlog
from .instance import RequestInstance, RequestStatus
from .scheduler import MySchedulerConf, MyScheduler

class MyInferenceEngineConf(Conf):
    def __init__(self):
        self.toker = TokenizationManagerConf()
        self.model = ModelingManagerConf()
        self.scheduler = MySchedulerConf()
        # --
        # other running specs
        self.report_interval = 10.0  # how many seconds to report things?

@MyInferenceEngineConf.conf_rd()
class MyInferenceEngine(Configurable):
    def __init__(self, conf: MyInferenceEngineConf, **kwargs):
        super().__init__(conf, **kwargs)
        conf: MyInferenceEngineConf = self.conf
        # --
        # tokenizer and model
        _toker_name = conf.toker.toker_name if conf.toker.toker_name else conf.model.model_conf.model_name  # by default the model_name
        self.toker = TokenizationManager(None, toker_name=_toker_name)  # tokenization
        self.model = ModelingManager(conf.model, toker=self.toker)
        # --
        # scheduling and queues
        self.scheduler = MyScheduler(conf.scheduler)
        # --
        zlog("Initializing MyInferenceEngine OK.")
        # --

    def get_status(self):
        return {"scheduler": str(self.scheduler), "mem_pool": self.model.describe_resources()}

    # --
    # a simple self-contained generation procedure
    def generate(self, inputs, sampling_params):
        conf: MyInferenceEngineConf = self.conf
        # --
        # make requests
        all_reqs = self._prepare_reqs(inputs, sampling_params)
        # tokenization
        _to_tokenize = [zz for zz in all_reqs if zz.input_ids is None]
        if _to_tokenize:
            _toker_outputs = self.toker([z.input_text for z in _to_tokenize])
            assert len(_toker_outputs['input_ids']) == len(_to_tokenize), "Mismatched size from toker outputs!"
            for zz, rr in zip(_to_tokenize, _toker_outputs['input_ids']):
                zz.input_ids = rr
        # running
        self.scheduler.add_reqs(all_reqs)
        _last_report = time.perf_counter()
        while True:
            next_batch = self.scheduler.schedule_next_batch()
            if next_batch is None:
                break  # all finished
            if next_batch.type == RequestStatus.PREFILL:  # prefilling stage
                next_ids = self.model.step_forward(next_batch.reqs, [r.input_ids for r in next_batch.reqs], forward_mode="prefill")
                for ridx, req in enumerate(next_batch.reqs):  # note: simply prefill at once!
                    req.set_status("decode")
                    req.curr_length = len(req.input_ids)
                    req.next_token_id = next_ids[ridx]
                    req.output_ids.append(next_ids[ridx])
            elif next_batch.type == RequestStatus.DECODE:  # decoding stage
                next_ids = self.model.step_forward(next_batch.reqs, [[r.next_token_id] for r in next_batch.reqs], forward_mode="decode")
                for ridx, req in enumerate(next_batch.reqs):  # note: simply prefill at once!
                    req.curr_length += 1
                    _next_id = next_ids[ridx]
                    if _next_id is None:  # note: None indicates finishing
                        req.set_status("finished")
                        self.model.release_resources(req)
                    else:
                        req.next_token_id = _next_id
                        req.output_ids.append(_next_id)
            else:
                raise RuntimeError(f"UNK batch type = {next_batch.type}")
            self.scheduler.finish_current_batch(next_batch)
            if time.perf_counter() - _last_report > conf.report_interval:
                _last_report = time.perf_counter()
                zlog(f"[MyInferenceEngine] {self.get_status()}", timed=True)
        # detok
        for _req in all_reqs:
            _req.output_text = self.toker.decode(_req.output_ids)
        # --
        return all_reqs

    # --
    # helpers

    def _prepare_reqs(self, inputs, sampling_params):
        # make the inputs canonical: List[str or List[int]], List[Dict]
        if isinstance(inputs, str) or (isinstance(inputs, list) and len(inputs) > 0 and isinstance(inputs[0], int)):
            inputs = [inputs]
        if isinstance(sampling_params, dict):
            sampling_params = [sampling_params]
        if len(inputs) != len(sampling_params):
            if len(sampling_params) != 1:
                zwarn(f"Number mismatched (non-broadcast-able) between inputs({len(inputs)}) and sampling_params({len(sampling_params)})!")
            if len(sampling_params) == 0:
                sampling_params = [{}]  # at least one
        # create requests
        ret = []
        for one_idx, one_input in enumerate(inputs):
            _kwargs = {"sampling_params": sampling_params[min(one_idx, len(sampling_params)-1)]}
            if isinstance(one_input, str):
                _kwargs["input_text"] = one_input
            else:
                _kwargs["input_ids"] = one_input
            one_req = RequestInstance(**_kwargs)
            ret.append(one_req)
        return ret

# --
# TODO(+N): todo list which may be improved in the future
"""
0. make sure results are correct by eval with real tasks
1. For-loop in MemPoolCache.update seems costly
2. use_distributed_runners and tp_size
3. batched running of prefill and maybe mixed step_forward of both prefill and decode
4. better job scheduling and support for online LLM server
"""
