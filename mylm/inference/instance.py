#

# data structure instances

__all__ = [
    "RequestInstance", "RequestStatus"
]

from typing import List
from enum import Enum

class RequestStatus(Enum):
    START = 0
    WAIT = 1
    PREFILL = 2
    DECODE = 3
    FINISHED = 4

def _get_req_status(status):
    if not isinstance(status, RequestStatus):
        status = {k.lower(): v for k, v in RequestStatus.__dict__.items() if isinstance(v, RequestStatus)}[status]
    return status

# one input request
class RequestInstance:
    def __init__(self, **kwargs):
        self.rid: str = None  # request ID
        self.input_text = ""  # as text or
        self.input_ids: List[int] = None  # directly with input ids
        self.sampling_params = {}  # parameters for sampling
        # --
        self.status: RequestStatus = RequestStatus.START  # status
        self.curr_length = 0  # current position (next idx to process)
        self.next_token_id = None  # next input token id
        # --
        self.output_ids: List[int] = None  # output ids
        self.output_text = ""
        # --
        self.__dict__.update(kwargs)  # for easy init
        # --

    def set_rid(self, rid):
        self.rid = rid

    def set_status(self, status):
        self.status = _get_req_status(status)
