#

from .mym import *

# --
# from name to model
def resolve_model_cls(model_type: str):
    from transformers import AutoModelForCausalLM
    regs = {"mym": MymForCausalLM}
    return regs.get(model_type, AutoModelForCausalLM)
