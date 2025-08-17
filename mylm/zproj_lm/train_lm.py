#

# a very simple version of LM

from collections import Counter
import math
import torch

from mylm import utils_torch
from mylm.modeling import ModelRunnerConf, ModelRunner
from mylm.tokenization import TokenizationManager
from mylm.training import MyTrainerConf, MyTrainer, MyDatasetConf, MyDataset, info_model, info_trainable_parameters
from mylm.utils import zlog, ZObject, ZHelper, Conf, Timer, init_everything

class MySimpleLMTrainerConf(MyTrainerConf):
    def __init__(self):
        super().__init__()
        # overall
        self.forward_fixed_size = -1  # truncating/padding things (overriding max/min)
        self.forward_len_max = -1  # maximum size
        self.forward_len_min = -1  # minimum size

class MySimpleLMTrainer(MyTrainer):
    def __init__(self, conf):
        super().__init__(conf)
        conf: MySimpleLMTrainerConf = self.conf
        # --
        if conf.forward_fixed_size > 0:  # overriding!
            self.len_ranges = [conf.forward_fixed_size, conf.forward_fixed_size]
        else:
            self.len_ranges = [conf.forward_len_min, conf.forward_len_max]
        # --

    def prep_tensors(self, t_ids, t_mask, t_mask_out):
        _mask_out = ((t_ids >= 0) & (t_mask > 0)).to(t_mask)  # note: NEG-id indicates non-output inputs
        if t_mask_out is not None:
            _mask_out = _mask_out * t_mask_out.to(_mask_out)
        _input_ids = t_ids.abs()  # abs!
        return _input_ids, t_mask, _mask_out

    def prep_pad(self, t, extra_size: int, value):
        _shape = utils_torch.get_shape(t)
        _shape2 = _shape[:-1] + [extra_size]
        _t2 = torch.full(_shape2, value, dtype=t.dtype, device=t.device)
        ret = torch.concat([t, _t2], dim=-1)
        return ret

    def run_model_one(self, model, t_ids, t_mask, t_extras=None):
        conf: MySimpleLMTrainerConf = self.conf
        _len0, _len1 = self.len_ranges
        # --
        # move them here to avoid large tensor
        _device = utils_torch.get_first_device(model)
        t_ids0, t_mask0 = t_ids.long().to(_device), t_mask.long().to(_device)
        t_ids1, t_mask1, t_mask_out1 = self.prep_tensors(t_ids0, t_mask0, None)
        _orig_len = utils_torch.get_shape(t_ids1)[-1]
        if _len0 >= 0 and _orig_len < _len0:  # padding
            _pad_id = model.toker.pad_token_id
            t_ids1, t_mask1, t_mask_out1 = [self.prep_pad(t, (_len0 - _orig_len), v) for t, v in zip([t_ids1, t_mask1, t_mask_out1], [_pad_id, 0, 0])]
        if _len1 >= 0 and _orig_len > _len1:  # truncating
            t_ids1, t_mask1, t_mask_out1 = t_ids1[..., :_len1], t_mask1[..., :_len1], t_mask_out1[..., :_len1]
        if conf.debug_print_step:
            zlog(f"Forward once with {t_ids1.shape} {t_ids1.flatten()[:10]}", timed=True)
        if t_extras is None:
            t_extras = {}  # no extras
        one_res = model(t_ids1, attention_mask=t_mask1, labels=t_ids1, **t_extras)
        # get loss
        _nll = one_res.loss
        ret_mask = t_mask_out1[..., 1:].to(_nll.device)  # [_bs, L-1]
        assert utils_torch.get_shape(_nll) == utils_torch.get_shape(ret_mask), "Loss shape mismatched!"  # directly loss!
        ret_nll = torch.where((ret_mask > 0), _nll, 0.)  # [_bs, L-1]
        extra_losses = getattr(one_res, "extra_losses", None)
        return ret_nll, ret_mask, extra_losses  # loss, mask, extra_losses

    def run_train(self, model, toker, data):
        conf: MySimpleLMTrainerConf = self.conf
        _next_fetch_new = True  # whether next with new data?
        _pad_id = toker.pad_token_id
        extra_info = {}
        input_ids, attention_mask = [data.pop(z) for z in ["input_ids", "attention_mask"]]
        t_extras = data
        one_loss, one_mask, extra_losses = self.run_model_one(model, input_ids, attention_mask, t_extras=t_extras)  # [_bs, L-1]
        all_loss, all_count = one_loss.float().sum(), one_mask.sum()  # []
        final_loss = all_loss / all_count.clamp(min=1.)  # div it, at least one!
        res_info = {'loss_full': all_loss.item(), 'loss_count': all_count.item(), 'loss_nll': final_loss.item()}
        extra_info.update({'shape': input_ids.shape, 'shape_loss': one_loss.shape, 'next_new': _next_fetch_new})
        if extra_losses is not None:
            for k, vs in extra_losses.items():
                vv = torch.stack([v.to(final_loss) for v in vs]).mean()
                final_loss = final_loss + vv
                res_info[f'loss_{k}'] = vv.item()
        ret = ZObject(loss=final_loss, extra_info=extra_info, res=res_info)
        return ret, _next_fetch_new

    def run_post_fb(self, model):  # clear stuffs here!
        pass  # nothing to do for now

    def run_test(self, model, toker, dataloader, test_recorder, test_num_batch=-1):
        # for simplicity
        all_loss, all_count, all_count_words = 0., 0., 0.
        _curr_num_batch = 0
        with test_recorder.go('inst'):
            for data in dataloader:
                one_res = self.run_train(model, toker, data)
                _curr_num_batch += 1
                all_loss += one_res.res['loss_full']
                all_count += one_res.res['loss_count']
                test_recorder.record({"batch": 1, "inst": one_res.extra_info['shape'][0]})
                if test_num_batch > 0 and _curr_num_batch >= test_num_batch:
                    break
        # --
        ret = test_recorder.summary("Final")
        log_ppl = all_loss / all_count
        ppl = math.exp(log_ppl)
        log2_ppl = math.log2(ppl)  # bit per unit
        _walpha = 1. if all_count_words == 0 else (all_count / all_count_words)
        # --
        zlog(f"Finished LM testing with: {all_loss}/{all_count}={log_ppl:.4f} log2={log2_ppl:.4f} PPL={ppl:.2f}\n" +
             f"\tRES-word: LPPL*{_walpha}={log_ppl*_walpha} PPL={math.exp(log_ppl*_walpha):.2f}\n" +
             f"\tOther stat: {ZHelper.printd_str(ret, sep=' ')}")
        ret.update({'log_ppl': log_ppl, 'log2_ppl': log2_ppl, 'ppl': ppl, 'zres': -ppl})  # note: higher result is better
        return ret
        # --

# --
# main running

class MainConf(Conf):
    def __init__(self):
        # model
        self.model_runner = ModelRunnerConf()
        # trainer
        self.model_trainer = MySimpleLMTrainerConf()
        # data
        self.train0 = MyDatasetConf('train0')  # train data
        self.dev0 = MyDatasetConf('dev0').direct_update(sharding='N')  # dev data (no sharding)

    def get_data_confs(self):
        ret = {}
        for k, v in self.__dict__.items():
            if isinstance(v, MyDatasetConf) and v.has_input_paths:
                ret[k] = v
        return ret

def sbase_getter(task=""):
    args = []
    if task == "":
        pass
    elif task == "s7b":  # standard 7B running
        _bsize, _ssize, _accu = 2, 4096, 16
        args += "model_name:meta-llama/Meta-Llama-3.1-8B tf_load_kwargs:local_files_only=1 valid_first:1 valid_nbatch:100".split()
        args += f"train0.input_paths:.rand dev0.input_paths:.rand".split()
        # args += f"train0.input_paths:output.jsonl dev0.input_paths:output.jsonl".split()
        # args += f"train0.input_paths:output.int64.bin dev0.input_paths:output.int64.bin".split()
        args += f"train0.batch_size:{_bsize} train0.seg_size:{_ssize} dev0.batch_size:{_bsize} dev0.seg_size:{_ssize} accu_batch:{_accu}".split()
        args += "max_uidx:50000 valid_ufreq:10000 save_ufreq:20000".split()
        args += "learning_rate:0.00005 weight_decay:0.1 lr_warmup_ratio:0.04 min_lr_ratio:0.1".split()
    else:
        raise NotImplementedError(f"UNK task of {task}")
    return args
    # --

def main():
    LOCAL_RANK, RANK, WORLD_SIZE = utils_torch.get_rank_info()  # note: read from ENV
    conf: MainConf = init_everything(MainConf(), rank=RANK, sbase_getter=sbase_getter, add_nn=False)
    # toker
    toker = TokenizationManager(toker_name=conf.model_runner.model_name)  # simply use model name!
    # data
    datasets = {k: MyDataset(v, name=k, d_toker=toker, d_rank=RANK, d_world_size=WORLD_SIZE) for k, v in conf.get_data_confs().items()}
    # model
    model_runner = ModelRunner(conf.model_runner)
    # run training
    trainer = MySimpleLMTrainer(conf.model_trainer)
    with Timer("Do LM Training"):
        model_engine = trainer.do_train(model_runner.model, toker, [v for k, v in datasets.items() if k.startswith("train")], [v for k, v in datasets.items() if k.startswith("dev")])
    # --

# python -mpdb -m mylm.zproj_lm.train_lm
if __name__ == '__main__':
    main()
