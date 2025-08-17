#

# configs for deepspeed

_BASE = {
  "train_micro_batch_size_per_gpu": 8,
  "gradient_accumulation_steps": 1,
  "gradient_clipping": 1.0,
  "optimizer": {
    "type": "AdamW",
    "params": {
      "lr": 0.00002,
      "betas": [
        0.9,
        0.95
      ],
      "weight_decay": 0.1
    }
  },
  "fp16": {
    "enabled": False
  },
  "bf16": {
     "enabled": False
  },
  # "zero_optimization": {
  #   "stage": 0,
  #   "overlap_comm": True,
  #   "reduce_bucket_size": 5e8
  # }
}

_ZERO3_OPT = {
  "stage": 3,
  "allgather_partitions": True,
  "allgather_bucket_size": 5e6,
  "overlap_comm": True,
  "reduce_scatter": True,
  "contiguous_gradients": True,
  # --
  # "stage3_max_live_parameters": 1e7,
  # "stage3_max_reuse_distance": 1e7,
  # "stage3_prefetch_bucket_size": 5e6,
  # "stage3_param_persistence_threshold": 1e6,
  # "reduce_bucket_size": 5e6,
  # "sub_group_size": 1e8,
  # "stage3_gather_16bit_weights_on_model_save": True,
  # --
  "stage3_max_live_parameters": 1e9,
  "stage3_max_reuse_distance": 1e9,
  "stage3_prefetch_bucket_size": 1e7,
  "stage3_param_persistence_threshold": 1e5,
  "reduce_bucket_size": 1e7,
  "sub_group_size": 1e9,
  # --
  # "offload_optimizer": {
  #   "device": "cpu"
  # },
  # "offload_param": {
  #   "device": "cpu"
  # }
}

LIB_DS = {
# --
"": _BASE | {
  "zero_optimization": {
    "stage": 0,
    "overlap_comm": True,
    "reduce_bucket_size": 5e8
  }
},
"zero2": _BASE | {
  "zero_optimization": {
    "stage": 2,
    "contiguous_gradients": True,
    "overlap_comm": True,
    "reduce_scatter": True,
    "reduce_bucket_size": 5e8,
    "allgather_bucket_size": 5e8
  }
},
"zero3": _BASE | {
  "zero_optimization": _ZERO3_OPT,
},
"zero3off": _BASE | {
  "zero_optimization": _ZERO3_OPT | {
      "offload_optimizer": {
        "device": "cpu",
        "pin_memory": True
      },
      "offload_param": {
        "device": "cpu",
        "pin_memory": True
      },
  },
},
# --
}
