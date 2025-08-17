#

__all__ = [
    "convert_conf",
]

# --
# conversion for configs (simplifying)

# helper
def _convert_dict(d: dict, table):
    for old_name, new_names in table:
        v = d[old_name]
        del d[old_name]
        if not isinstance(new_names, list):
            new_names = [new_names]
        for new_name in new_names:
            d[new_name] = v
    return d

# from mistral to llama
def _conv_mistral(config_dict: dict):
    assert not config_dict["sliding_window"], "More recent models do not use this!"
    return config_dict

# from qwen2 to llama
def _conv_qwen2(config_dict: dict):
    assert not config_dict["use_sliding_window"], "More recent models do not use this!"
    config_dict["attention_bias"] = True
    return config_dict

CONV_CONF = {
    "llama": (lambda x: x),
    "mistral": _conv_mistral,
    "qwen2": _conv_qwen2,
}

def convert_conf(config_dict):
    ff = CONV_CONF[config_dict['model_type']]
    ret = ff(config_dict)
    return ret
