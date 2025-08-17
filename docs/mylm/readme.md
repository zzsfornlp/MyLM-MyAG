## Some Notes about mylm (a simple LM toolkit for LM training and inference)

### General Notes
- This toolkit does NOT aim to provide a full-fledged training/inference framework, but hopefully a simple & minimal & usable toolkit that is relatively easy to understand.
- Many design choices and implementation are inspired and borrowed from vllm and sglang; but (hopefully) things may be simpler here (since again this aims to provide a minimal example without too much efficiency optimization and use-case coverage).
- For inference, the main things that are different to `model.generate` are continuous batching (step-level scheduling; from orca) and paged attention (from vllm).
- But things can still be reasonably efficient and usable with this toolkit (see [this case](/mylm/zproj_lm/scripts/test_engine.py) for a testing example).
- Examples:
  - Training: See [`train_lm.py`](/mylm/zproj_lm/train_lm.py) with an example of vanilla LM training.
  - Inference: See [`test_engine.py`](/mylm/zproj_lm/scripts/test_engine.py) with an example of how to use the inference engine.

### mylm.utils & mylm.utils_torch
- `mylm.utils` is basically `mspx.utils`, a collection of helpful tools from previous projects.
- `mylm.utils_torch` is basically `mspx.nn`, some tools for easier usage of pytorch.

### mylm.tokenization
- The component that handles the tokenization and detokenization process, see the manager script [here](/mylm/tokenization/manager.py).
- Currently, it is only a simple wrapper around Transformer's tokenizer, which can be extended to support more features if needed.

### mylm.modeling
- This component directly handles the LM models:
- [model_runner.py](/mylm/modeling/model_runner.py)
  - The runner class that directly contains the LM models on one GPU (`ModelRunner.model`); this can be a piece of TP-sliced model.
  - This class also contains a KV-memory-pool for paged attention inference (`ModelRunner.kv_pool`); in training, use `use_mem_pool=0` to disable this.
  - The `step_forward` function deals with the case of one step forward in paged-attention based inference. Currently, it only supports two mode:
    - `forward_mode=="prefill" and batch_size==1`: prefill by forwarding one sequence of tokens and store KV caches into the corresponding indexes of the pool.
    - `forward_mode==decode`: decode one token with a batch of instances and corresponding store the KV caches.
    - This function will return a list of sampled tokens for the next step (for prefill, only the last hidden state is used for prediction).
- [model_loader.py](/mylm/modeling/model_loader.py)
  - The `ModelLoader` class handles the initializing and loading of a LM model, called from `ModelRunner.load_model`.
- [models/mym.py](/mylm/modeling/models/mym.py)
  - Mostly a replica from `transformers.models.llama`, but with some simplifications and additional support for paged attention (using a specialized type of cache).
  - See `MymAttetion.forward`: if `past_key_value` has the function of `can_do_attn_forward`, then we will directly use `past_key_value.attn_forward` to handle the attention calculation, which might involve external meta data such as indexes in the page table.
  - Misc: added direct support of liger-kernels with the flag `mym_apply_liger`.
- [mem/mem_pool.py](/mylm/modeling/mem/mem_pool.py)
  - The class `MemoryPool` manages the page table that contains the KV caches.
  - This (somewhat ugly) class is a mix of two classes: KV cache buffer managers (`MemoryPool._buffers`) and memory management units (`MemoryPool._free_slots`). The former contains the chunks of real KV cache tensors, while the latter records the availability of free slots (pages).
  - The `malloc` and `free` methods of this class are used for memory allocation and freeing.
- [mem/mem_pool_cache.py](/mylm/modeling/mem/mem_pool_cache.py)
  - `MemPoolCache` is a special cache that supports paged attetion. It is specifically constructed at the beginning of every decoding step (`ModelRunner.step_forward`) with the information of current inputs and their corresponding page table indexes.
  - `MemPoolCache.update` receives the newly calculated KV states and store them into corresponding page table entries.
  - `MemPoolCache.get_seq_length` returns a tensor of each instance's past length, since each item in a batch may have different previous lengths.
  - Currently, things are different for the two modes:
    - For prefill: Nothing is prepared and we actually do not use any paged attention calls (`can_do_attn_forward==False`), in this case, the original LM's attention forward is utilized since we are assuming that we are prefilling with NO previous KV caches. Only `MemPoolCache.update` is utilized in this case.
    - For decode: We will utilize the kernels from `flashinfer` to do the jobs, `_init_wrapper` is called to prepare the corresponding wrapper and planning.
- [manager.py](/mylm/modeling/manager.py)
  - The class of `ModelingManager` handles the modeling part for inference. If extended, it can support async-model-calling and distributed running of TP-sliced models (to be implemented).
  - Currently, we assume that all the model pieces and all the layers have the same KV pool management strategies, and we thus use ONE `ModelingManager.overall_kv_pool` to handle the memory management. For each request, we have a `ResourceEntry` for that, recording the allocated page indexes (`ResourceEntry.page_idxes`), last page's used size (`ResourceEntry.last_size`) and the current step's starting position (`ResourceEntry.current_start`).
  - For each step, `ModelingManager.step_forward` first allocates corresponding memory pages for the input requests and prepare the corresponding meta-data for paged attention. Then, it calls the real model runners for this step, and finally collect the outputs. It also checks stopping criteria at the end and return None if a request should stop.
- Special notes:
  - There can be overlaps between the `ModelingManager` and the `MyInferenceEngine`, since they both aim to support inference. Actually things can be made easier by merging these two classes if not considering further extensions to distributed running. The general intuition is to leave things are specific to the models to `ModelingManager` and put other jobs like scheduling to `MyInferenceEngine` (for example, `MyInferenceEngine` knows nothing about torch and tensors).
  - For model training, `mem/*` and `manager.py` are not used. We can directly run distributed training with `ModelRunner` by using tools like fsdp and deepspeed.

### mylm.inference
- [engine.py](/mylm/inference/engine.py)
  - The class of `MyInferenceEngine` is an overall class for LM inference, containing `TokenizationManager`, `ModelingManager` and `MyScheduler`.
  - Currently, we only support offline batched decoding, with the function of `MyInferenceEngine.generate`. It simply first tokenizes everything, fire the scheduler and do perform all the jobs and finally detokenize. To support online service, more careful handlings of multiprocessing and messages are needed.
  - Currently, we only support separate single-instance prefilling and batched decoding: that is, for each step, we can only perform either prefilling with batch_size==1 or batched decoding; the decision of how to scheduling things is determined by the scheduler.
  - Note: for batched prefilling, it would be better to support chunked prefilling or even mixture of prefilling and decoding; things will be more complicated, but basically the main missing piece is that we need some more supports of paged attention kernels that support these modes.
- [instance.py](/mylm/inference/instance.py)
  - `RequestInstance` contains the basic (surface) information for a request. (The inner information about page table entries is stored in the `ModelingManager.resource_allocation_map`).
  - A request can be in different status: see `RequestStatus`.
- [scheduler.py](/mylm/inference/scheduler.py)
  - `MyScheduler` is a simple scheduler that decides the next step to run (`MyScheduler.schedule_next_batch`). It returns the next batch of `RequestInstance` to run.
  - Currently, we adopt a very simple scheduling strategy: see the comments of the method of `MyScheduler.schedule_next_batch` for details.

### mylm.training
- [data.py](/mylm/training/data.py)
  - `MyDataset` provides a IterableDataset for data streaming. There can be two modes:
  - `yield_data_bin`: binary mode that directly reads a pre-processed (tokenized) binary data (directly readable from numpy.memmap).
  - `yield_data_plain`: json mode that reads from json files and do tokenization on the fly.
  - `yield_data_rand`: a third debugging mode that make some faked data.
  - For json mode, there is an option of using multi-processing to hide the latency of tokenization (since model training is usually slower than tokenization). Specify `runner.num_worker` to be larger than 0 to enable multi-processing.
  - In `MyDataset`, we do data collate and rank-wise distributed-training slicing all by ourselves; basically `MyDataset` is a self-contained data iterator.
- [trainer.py](/mylm/training/trainer.py)
  - `MyTrainer` is a trainer to train the LM, it supports underlying tools of both fsdp and deepspeed for distributed training.
  - Nothing too special to describe here, just a vanilla and minimal trainer. Similar to `transformers.Trainer`, but with minimal functionalities.
