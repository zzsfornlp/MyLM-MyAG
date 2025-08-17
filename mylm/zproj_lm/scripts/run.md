### Model Running

- // gcc-9
```bash
yum install -y centos-release-scl
yum install -y devtoolset-9-gcc devtoolset-9-gcc-c++
source /opt/rh/devtoolset-9/enable
export CXX=/opt/rh/devtoolset-9/root/usr/bin/g++
export CC=/opt/rh/devtoolset-9/root/usr/bin/gcc
```

- // settings
```bash
MAIN_DIR=/your/path/to/main/dir/
_CACHE=${MAIN_DIR}/../_cache/
export PYTHONPATH=${MAIN_DIR}/src
#export PYTHONPATH=${MAIN_DIR}/zopenrlhf
export TRANSFORMERS_CACHE=$_CACHE
export HF_DATASETS_CACHE=$_CACHE
conda activate myenv
#conda activate openrlhf
```

```bash
# simple training
#LOCAL_RANK=0 RANK=0 WORLD_SIZE=1 MASTER_ADDR=localhost MASTER_PORT=29512 python3 -mpdb -m mylm.zproj_lm.train_lm --local_rank=0 my_device:0 ...
# -- fsdp
_TRAIN_ARGS="log_append:1 log_file:_log conf_output:_conf use_fsdp:1 fsdp_shard:full fsdp_auto_wrap_keys:DecoderLayer fsdp_ac_wrap_keys:DecoderLayer fsdp_cpu_offload:param model_init_dtype:bf16 use_mem:0 precision:bf16 model_extra_config:mym_att_func=flash2,mym_apply_liger=1"
OMP_NUM_THREADS=4 torchrun --nproc-per-node=2 -m mylm.zproj_lm.train_lm conf_sbase:task=s7b report_ufreq:1 valid_first:0 $_TRAIN_ARGS model_name:../../2410critic/_orig_runs/Llama-3.1-8B-Instruct/ debug_print_step:1 train0.debug_print_data:1
# train0.input_paths:output.jsonl dev0.input_paths:output.jsonl train0.num_worker:1 train0.use_zmq:1
# -- deepspeed
#_TRAIN_ARGS="log_append:1 log_file:_log conf_output:_conf model_init_dtype:bf16 use_mem:0 deepspeed:1 ds_base:zero3off ds_extras:bf16.enabled=1 model_init_dtype:bf16 use_mem:0 precision:bf16 model_extra_config:mym_att_func=flash2,mym_apply_liger=1,gradient_checkpointing=1"
#deepspeed --module mylm.zproj_lm.train_lm conf_sbase:task=s7b report_ufreq:1 valid_first:0 $_TRAIN_ARGS model_name:../../2410critic/_orig_runs/Llama-3.1-8B-Instruct/ debug_print_step:1
# --
# training speed testing (??x16x2x4K)
# deepspeed: [8xA100] no-cpu-offload=41s with-cpu-offload=51s [2xA100] no-cpu-offload=OOM with-cpu-offload=86s
# fsdp: [8xA100] no-cpu-offload=38s with-cpu-offload=45s [2xA100] no-cpu-offload=40s(OOM in step2) with-cpu-offload=66s(51s?)
```
