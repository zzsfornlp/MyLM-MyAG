#

# - starting from mspx/core/mym/modeling.py (transformers.__version__ = "4.44.0")
# mostly adapted from "modeling_llama" (slightly simplifying) and adapting to (transformers.__version__ = "4.49.0") -> pip install transformers==4.49.0

__all__ = [
    "MymConfig", "MymForCausalLM",
]

from typing import Tuple, Optional, List, Union
from copy import deepcopy

import torch
from torch import nn
from torch.nn import CrossEntropyLoss
from torch.nn import functional as F

from transformers.activations import ACT2FN
from transformers.configuration_utils import PretrainedConfig
from transformers.modeling_utils import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_rope_utils import rope_config_validation
from transformers.cache_utils import Cache, DynamicCache, StaticCache

from mylm.utils import zwarn_once, zwarn

# --
# config

class MymConfig(PretrainedConfig):
    model_type = "mym"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(self, **kwargs):
        # --
        # original ones from llama
        self.vocab_size = kwargs.pop("vocab_size", 32000)
        self.max_position_embeddings = kwargs.pop("max_position_embeddings", 2048)
        self.hidden_size = kwargs.pop("hidden_size", 4096)
        self.intermediate_size = kwargs.pop("intermediate_size", 11008)
        self.num_hidden_layers = kwargs.pop("num_hidden_layers", 32)
        self.num_attention_heads = kwargs.pop("num_attention_heads", 32)
        # for backward compatibility
        _num_key_value_heads = kwargs.pop("num_key_value_heads", 32)
        if _num_key_value_heads is None:
            _num_key_value_heads = self.num_attention_heads
        self.num_key_value_heads = _num_key_value_heads
        self.hidden_act = kwargs.pop("hidden_act", "silu")
        self.initializer_range = kwargs.pop("initializer_range", 0.02)
        self.rms_norm_eps = kwargs.pop("rms_norm_eps", 1e-6)
        # self.pretraining_tp = kwargs.pop("pretraining_tp", 1)  # not using this field
        self.use_cache = kwargs.pop("use_cache", True)
        self.rope_theta = kwargs.pop("rope_theta", 10000.0)
        self.rope_scaling = kwargs.pop("rope_scaling", None)
        self.attention_bias = kwargs.pop("attention_bias", False)
        self.attention_dropout = kwargs.pop("attention_dropout", 0.0)
        self.mlp_bias = kwargs.pop("mlp_bias", False)
        _head_dim = kwargs.pop("head_dim", None)
        self.head_dim = _head_dim if _head_dim is not None else self.hidden_size // self.num_attention_heads
        # Validate the correctness of rotary position embeddings parameters
        # BC: if there is a 'type' field, move it to 'rope_type'.
        if self.rope_scaling is not None and "type" in self.rope_scaling:
            self.rope_scaling["rope_type"] = self.rope_scaling["type"]
        rope_config_validation(self)
        # --
        # mistral & qwen
        self.sliding_window = kwargs.pop("sliding_window", None)  # by default no use of sliding-window
        # mine
        self._mym_ln_type = kwargs.pop("mym_ln_type", "llama_rms")  # layer-norm type
        self.mym_orig_model_type = kwargs.pop("model_type", None)  # converting from which original model type
        self.mym_att_func = kwargs.pop("mym_att_func", "sdpa")  # plain/flash2/sdpa
        self.mym_apply_liger = kwargs.pop("mym_apply_liger", False)  # try to apply liger-kernel
        self.gradient_checkpointing = kwargs.pop("gradient_checkpointing", False)  # use gradient_checkpointing?
        # --
        super().__init__(
            pad_token_id=kwargs.pop("pad_token_id", None),
            bos_token_id=kwargs.pop("bos_token_id", 1),
            eos_token_id=kwargs.pop("eos_token_id", 2),
            tie_word_embeddings=kwargs.pop("tie_word_embeddings", False),
            **kwargs,
        )
        # --

    @property
    def mym_ln_type(self):
        if self._mym_ln_type == "llama_rms" and self.mym_apply_liger:
            return "llama_rms_liger"
        else:
            return self._mym_ln_type

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        from ._conv import convert_conf
        final_dict = convert_conf(config_dict)
        ret = super().from_dict(final_dict, **kwargs)
        return ret

    @classmethod
    def from_json_file(cls, json_file):
        config_dict = cls._dict_from_json_file(json_file)
        return cls.from_dict(config_dict)

# --
# modules

from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding as MymRotaryEmbedding
from transformers.models.llama.modeling_llama import rotate_half, apply_rotary_pos_emb, repeat_kv

def get_layer_norm(ln_type: str, hidden_size: int, eps):
    if ln_type == "llama_rms":
        from transformers.models.llama.modeling_llama import LlamaRMSNorm
        return LlamaRMSNorm(hidden_size, eps)
    elif ln_type == "llama_rms_liger":
        from liger_kernel.transformers import LigerRMSNorm  # liger::rms_norm
        return LigerRMSNorm(hidden_size, eps)
    else:
        from torch.nn import LayerNorm
        return LayerNorm(hidden_size, eps)

class MymMLP(nn.Module):
    def __init__(self, config: MymConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=config.mlp_bias)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=config.mlp_bias)
        self.act_fn = ACT2FN[config.hidden_act]

    def forward(self, x):
        if self.config.mym_apply_liger:
            from liger_kernel.ops.swiglu import LigerSiLUMulFunction  # liger::swiglu
            t_out = self.down_proj(LigerSiLUMulFunction.apply(self.gate_proj(x), self.up_proj(x)))
        else:
            t_up = self.up_proj(x)  # [..., Dh]
            t_gate = self.act_fn(self.gate_proj(x))  # [..., Dh]
            t_out = self.down_proj(t_gate * t_up)  # [..., D]
        return t_out

class MymAttention(nn.Module):
    def __init__(self, config: MymConfig, layer_idx: int):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self._attn_func = getattr(self, f"_attn_{config.mym_att_func}")
        # --
        self.attention_dropout = config.attention_dropout
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = (self.hidden_size // self.num_heads) if config.head_dim is None else config.head_dim
        self.num_key_value_heads = config.num_key_value_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.max_position_embeddings = config.max_position_embeddings
        self.rope_theta = config.rope_theta
        self.is_causal = True
        if config.head_dim is None:  # for the default case
            assert (self.head_dim * self.num_heads) == self.hidden_size
        # self.rotary_emb = self._get_rotary_emb(self.config)  # put it at the outside
        self.scaling = (self.head_dim ** -0.5)
        # --
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)
        # --

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # (cos, sin)
        past_key_value = None,
    ):
        # --
        bsz, q_len, _ = hidden_states.size()
        # proj
        query_states = self.q_proj(hidden_states)  # [bs, Lq, D]
        key_states = self.k_proj(hidden_states)  # [bs, Lk, D]
        value_states = self.v_proj(hidden_states)  # [bs, Lv, D]
        query_states = query_states.view(bsz, q_len, self.num_heads, self.head_dim).transpose(1, 2)  # [bs, H, Lq, D']
        key_states = key_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)  # [bs, H, Lk, D']
        value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)  # [bs, H, Lv, D']
        # apply rope
        cos, sin = position_embeddings
        if self.config.mym_apply_liger:
            from liger_kernel.transformers import liger_rotary_pos_emb  # liger::rope
            query_states, key_states = liger_rotary_pos_emb(query_states, key_states, cos, sin)
        else:
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        # concat past
        if past_key_value is not None:  # reuse k, v, self_attention
            key_states, value_states = past_key_value.update(key_states, value_states, self.layer_idx)
        # --
        _can_do_attn_forward = getattr(past_key_value, "can_do_attn_forward", False)
        if _can_do_attn_forward:  # let the cache perform the attention
            attn_output_mid, attn_weights = past_key_value.attn_forward(query_states, self.layer_idx)
        else:  # calculate things with ours
            # repeat k/v heads if n_kv_heads < n_heads
            key_states = repeat_kv(key_states, self.num_key_value_groups)  # [bs, H, Lk, D']
            value_states = repeat_kv(value_states, self.num_key_value_groups)  # [bs, H, Lv, D']
            # attention
            attn_drop_rate = self.attention_dropout if self.training else 0.
            attn_output_mid, attn_weights = self._attn_func(query_states, key_states, value_states, attention_mask, attn_drop_rate)  # [bs, H, Lq, Dh]
        # final output
        attn_output = attn_output_mid.transpose(1, 2).contiguous().view(bsz, q_len, -1)  # [bs, Lq, D]
        attn_output = self.o_proj(attn_output)  # [bs, Lq, D]
        # --
        return attn_output, attn_weights, past_key_value

    # --
    # attn implementations

    def _attn_plain(self, query_states, key_states, value_states, attention_mask, attn_drop_rate: float):
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scaling  # [*, H, Lq, Lk]
        # _attn_logit_softcapping = self.config.attn_logit_softcapping
        # if _attn_logit_softcapping is not None:
        #     attn_weights = attn_weights / _attn_logit_softcapping
        #     attn_weights = torch.tanh(attn_weights)
        #     attn_weights = attn_weights * _attn_logit_softcapping
        if attention_mask is not None:  # no matter the length, we just slice it
            # causal_mask = attention_mask[:, :, :, : key_states.shape[-2]]
            attn_weights = attn_weights + attention_mask
        attn_weights = nn.functional.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = nn.functional.dropout(attn_weights, p=attn_drop_rate, training=self.training)
        attn_output = torch.matmul(attn_weights, value_states)  # [*, H, Lq, D]
        # --
        return attn_output, attn_weights

    def _attn_flash2(self, query_states, key_states, value_states, attention_mask, attn_drop_rate: float):
        from flash_attn import flash_attn_func
        # note: simply ignore attention_mask here, might be errored if having special attention_mask!!
        if attention_mask is not None:
            zwarn_once("Ignore attention_mask in _attn_flash2!")
        # _sliding_window = self.config.get_sliding_window(self.layer_idx, self)
        # if _sliding_window is not None and _sliding_window >= 0:
        #     _window_size = (_sliding_window, _sliding_window)
        # else:
        #     _window_size = (-1, -1)
        # _softcap = self.config.attn_logit_softcapping if self.config.attn_logit_softcapping else 0.
        # attn_output = flash_attn_func(query_states.transpose(1, 2), key_states.transpose(1, 2), value_states.transpose(1, 2), dropout_p=attn_drop_rate, causal=self.is_causal, softmax_scale=self.scaling, softcap=_softcap, window_size=_window_size)
        attn_output = flash_attn_func(query_states.transpose(1, 2), key_states.transpose(1, 2), value_states.transpose(1, 2), dropout_p=attn_drop_rate, causal=self.is_causal, softmax_scale=self.scaling)
        return attn_output.transpose(1, 2), None

    def _attn_sdpa(self, query_states, key_states, value_states, attention_mask, attn_drop_rate: float):
        # assert self.config.attn_logit_softcapping is None, "attn_logit_softcapping not implemented for this mode!"
        if query_states.device.type == "cuda" and attention_mask is not None:  # to avoid potential sdpa bug?
            query_states = query_states.contiguous()
            key_states = key_states.contiguous()
            value_states = value_states.contiguous()
        # attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states, is_causal=True, dropout_p=attn_drop_rate)
        attn_output = F.scaled_dot_product_attention(query_states, key_states, value_states, attn_mask=attention_mask, dropout_p=attn_drop_rate, scale=self.scaling)
        return attn_output, None

class MymDecoderLayer(nn.Module):
    def __init__(self, config: MymConfig, layer_idx: int):
        super().__init__()
        self.config = config
        # --
        self.layer_idx = layer_idx
        self.self_attn = MymAttention(config, layer_idx)
        self.mlp = MymMLP(config)
        self.input_layernorm = get_layer_norm(config.mym_ln_type, config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = get_layer_norm(config.mym_ln_type, config.hidden_size, eps=config.rms_norm_eps)
        # --

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,  # (cos, sin)
        past_key_value = None,
    ):
        # --
        if past_key_value is not None:
            if isinstance(past_key_value, DynamicCache):
                past_key_value = DynamicCache.from_legacy_cache(past_key_value.to_legacy_cache())
            else:
                past_key_value = past_key_value.clone()  # copy to avoid in-place modification to cause problems when gradient-checkpointing
        # --
        attn_input = self.input_layernorm(hidden_states)  # [bs, L, D]
        attn_output, attn_weights, present_key_value = self.self_attn(
            hidden_states=attn_input,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
            past_key_value=past_key_value,
        )  # [bs, L, D]
        attn_output = attn_output + hidden_states  # [bs, L, D]
        mlp_input = self.post_attention_layernorm(attn_output)
        mlp_output = self.mlp(mlp_input)  # [bs, L, D]
        final_output = mlp_output + attn_output  # [bs, L, D]
        # --
        return final_output, attn_weights, present_key_value

# --
# models

class MymPreTrainedModel(PreTrainedModel):
    config_class = MymConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["MymDecoderLayer"]
    _skip_keys_device_placement = "past_key_values"
    _supports_flash_attn_2 = True
    _supports_sdpa = True
    _supports_cache_class = True

    def _init_weights(self, module):
        if hasattr(module, "my_reset_parameters"):  # NOT using reset_parameters since some modules (like Linear) have their own
            getattr(module, "my_reset_parameters")()  # directly call it
        else:  # simply use the default one!
            super()._init_weights(module)

# --
# helper for causal mask
def _prep_mask(t_input, t_mask, t_smask=None, sliding_window: int = None):
    _dtype, _device = t_mask.dtype, t_mask.device
    # first prepare it as: 0=nope, 1=valid
    size_bs, size_lc = list(t_input.shape)[:2]  # [bs, Lc]
    size_lpc = t_mask.shape[-1]  # [Lp+Lc]
    # first prepare the causal ones for the input
    t_arange_c = torch.arange(size_lc).to(_device)  # [Lc]
    t_arange_pc = torch.arange(size_lpc).to(_device) - (size_lpc - size_lc)  # [Lp+Lc]
    ret = (t_arange_c.unsqueeze(-1) >= t_arange_pc)  # [Lc, Lp+Lc]
    if sliding_window is not None and sliding_window >= 0:
        ret = ret & (t_arange_c.unsqueeze(-1) <= t_arange_pc + sliding_window)  # [Lc, Lp+Lc]
    ret = ret.to(_dtype)
    # then apply input mask
    ret = ret * t_mask.unsqueeze(-2)  # [bs, Lc, Lp+Lc]
    if t_smask is not None:
        ret = ret * t_smask  # [bs, Lc, Lp+Lc]
    ret = ret.unsqueeze(-3)  # [bs, 1, Lc, Lp+Lc]
    # final converting: use float!
    final_ret = torch.zeros(ret.shape, dtype=t_input.dtype, device=t_input.device)
    # note: no need to mask if the full seq is NIL
    final_ret.masked_fill_(((ret <= 0) & (ret.sum(-1, keepdims=True) > 0)), torch.finfo(t_input.dtype).min)  # [bs, 1, Lc, Lp+Lc]
    # breakpoint()
    return final_ret
# --

class MymModel(MymPreTrainedModel):
    def __init__(self, config: MymConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([MymDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)])
        self.norm = get_layer_norm(config.mym_ln_type, config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = self._get_rotary_emb(config=config)
        self.gradient_checkpointing = config.gradient_checkpointing
        if self.gradient_checkpointing:
            self.gradient_checkpointing_enable()
        # Initialize weights and apply final processing
        self.post_init()
        # --

    def _get_rotary_emb(self, config):
        # config2 = deepcopy(config)
        # if config2.head_dim is not None:  # note: trick for new rotary cls
        #     config2.hidden_size = config2.num_attention_heads * config2.head_dim
        ret = MymRotaryEmbedding(config=config)
        return ret

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        special_attention_mask = None,
    ) -> Union[Tuple, BaseModelOutputWithPast]:
        # --
        # assert self.config.pretraining_tp <= 1, "Simply not supported!"
        # --
        # prepare inputs
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict
        # retrieve input_ids and inputs_embeds
        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("You cannot specify both decoder_input_ids and decoder_inputs_embeds at the same time")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape
        elif inputs_embeds is not None:
            batch_size, seq_length, _ = inputs_embeds.shape
        else:
            raise ValueError("You have to specify either decoder_input_ids or decoder_inputs_embeds")
        # --
        # handle past
        past_key_values_length = 0
        if past_key_values is not None:
            past_key_values_length = past_key_values.get_seq_length()  # either Number or [bs, 1]
            if not isinstance(past_key_values_length, int):
                _past_lengths = past_key_values_length.flatten().tolist()
                if len(set(_past_lengths)) == 1:
                    past_key_values_length = _past_lengths[0]  # simply use one value for them all
        # --
        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = past_key_values_length + torch.arange(seq_length, dtype=torch.long, device=device)  # [bs?, L]
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        else:
            position_ids = position_ids.view(-1, seq_length).long()
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if attention_mask is None and isinstance(past_key_values_length, int):  # [bs, Lp+Lc]
            attention_mask = torch.ones((batch_size, past_key_values_length+seq_length)).to(inputs_embeds)
            _attn_mask = _prep_mask(inputs_embeds, attention_mask, t_smask=special_attention_mask)  # [bs, 1, Lc, Lp+Lc]
        else:
            zwarn_once(f"Without attn_mask inside for past_key_values_length!!")
            _attn_mask = None
        # --
        # go through the layers
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)  # cos/sin
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None
        if use_cache and past_key_values is None:
            zwarn_once("Simply use the default cache for the use_cache mode!")
            past_key_values = DynamicCache()
        for decoder_idx, decoder_layer in enumerate(self.layers):
            _curr_mask = _attn_mask
            if output_hidden_states:
                all_hidden_states += (hidden_states,)
            if self.gradient_checkpointing and self.training:
                layer_outputs = self._gradient_checkpointing_func(
                    decoder_layer.__call__,
                    hidden_states,
                    _curr_mask,
                    position_embeddings,
                    past_key_values,
                )
            else:
                layer_outputs = decoder_layer(
                    hidden_states=hidden_states,
                    attention_mask=_curr_mask,
                    position_embeddings=position_embeddings,
                    past_key_value=past_key_values,
                )
            t_output, t_attn, past_key_values = layer_outputs
            hidden_states = t_output
            if output_attentions:
                all_self_attns += (t_attn, )
        hidden_states = self.norm(hidden_states)  # final norm!
        # add hidden states from the last decoder layer
        if output_hidden_states:
            all_hidden_states += (hidden_states,)
        next_cache = past_key_values if use_cache else None
        if not return_dict:
            return (hidden_states, next_cache, all_hidden_states, all_self_attns)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=next_cache,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )

class MymForCausalLM(MymPreTrainedModel):
    _tied_weights_keys = ["lm_head.weight"]

    def __init__(self, config):
        super().__init__(config)
        self.model = MymModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        # Initialize weights and apply final processing
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def set_decoder(self, decoder):
        self.model = decoder

    def get_decoder(self):
        return self.model

    def compute_output_logits(self, hidden_states):
        logits = self.lm_head(hidden_states)
        return logits

    def compute_loss(self, hidden_states, labels):
        if self.config.mym_apply_liger:
            from liger_kernel.transformers import LigerFusedLinearCrossEntropyLoss  # liger::loss
            lce = LigerFusedLinearCrossEntropyLoss(reduction='none')
            shift_hidden_states = hidden_states[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            _orig_shape = list(shift_labels.shape)  # [bs, L-1]
            shift_hidden_states = shift_hidden_states.view(-1, shift_hidden_states.shape[-1])
            shift_labels = shift_labels.view(-1)
            logits = None
            loss = lce(self.lm_head.weight, shift_hidden_states, shift_labels).view(_orig_shape)  # [bs, L-1]
        else:
            logits = self.compute_output_logits(hidden_states)
            loss = - logits[..., :-1, :].log_softmax(-1, dtype=torch.float32).gather(-1, labels[:, 1:, None]).squeeze(-1)  # [_bs, L-1]
        return logits, loss

    def forward(
        self,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = True,  # note: always return_dict!!
        special_attention_mask = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
            special_attention_mask=special_attention_mask,
        )
        hidden_states = outputs[0]
        logits, loss = None, None
        if labels is not None:
            logits, loss = self.compute_loss(hidden_states, labels)
        else:
            logits = self.compute_output_logits(hidden_states)
        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
