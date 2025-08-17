#

# for instance scheduling
# (this procedure is fully sync, handle nothing about async/para)

__all__ = [
    "MySchedulerConf", "MyScheduler", "MySchedulerBatch"
]

from collections import namedtuple
from mylm.utils import Conf, Configurable
from .instance import RequestStatus

class MySchedulerConf(Conf):
    def __init__(self):
        self.policy = "fcfs"  # fcfs=first_come_first_service, long=longest
        self.rid_prefix = "R"  # prefix for the request ID
        self.max_running_requests = 64  # upper bound of the run_req_list
        self.min_running_requests = 32  # prefer prefilling if <this
        self.prefill_batch_size = 1  # <=0 means no-limit

MySchedulerBatch = namedtuple('MySchedulerBatch', ['reqs', 'type'])

@MySchedulerConf.conf_rd()
class MyScheduler(Configurable):
    def __init__(self, conf: MySchedulerConf, **kwargs):
        super().__init__(conf, **kwargs)
        conf: MySchedulerConf = self.conf
        # --
        self.req_count = 0  # as request ID
        self.waiting_req_list = []  # waiting list (as adding order)
        self.running_req_list = []  # running(prefill or decode) list
        self.finished_req_list = []  # finished list
        self.last_time_prefill = False  # should we still continue to fill to the max?
        # --
        self._select_policy = getattr(self, f"_select_{conf.policy}")  # selecting function

    def __repr__(self):
        return f"MyScheduler(req_count={self.req_count}, Lwait={len(self.waiting_req_list)}, Lrun={len(self.running_req_list)}, Lfin={len(self.finished_req_list)})"

    # add reqs to the waiting list
    def add_reqs(self, reqs):
        conf: MySchedulerConf = self.conf
        for rr in reqs:
            rr.set_rid(f"{conf.rid_prefix}{self.req_count}")
            rr.set_status(RequestStatus.WAIT)
            rr.output_ids = []
            self.req_count += 1
            self.waiting_req_list.append(rr)  # add to the waiting list

    """
    Overall Scheduling Strategy:
    For simplicity, we use a simple heuristic to balance throughput and latency:
        - still do prefill and decoding separately;
        - if len(running)<min_running_requests, then start the prefilling mode;
        - switch back to decoding mode if reaching max_running_requests;
    The selection of prefilling instances follows the specified policy.
    """
    # schedule a new batch at the beginning of an iteration
    def schedule_next_batch(self):
        conf: MySchedulerConf = self.conf
        # --
        assert conf.prefill_batch_size == 1, "Currently only allow prefilling with bs=1"  # TODO(+N): for simplicity, simply prefill with batch-size==1
        # to grab more instances?
        _prefill_reqs = [z for z in self.running_req_list if z.status == RequestStatus.PREFILL]
        if self.last_time_prefill or len(self.running_req_list) < conf.min_running_requests:  # if in prefilling phase or need new insts
            _grabbing_size = conf.max_running_requests - len(self.running_req_list)  # we need this amount more new insts
            if conf.prefill_batch_size > 0:
                _grabbing_size = min(conf.prefill_batch_size - len(_prefill_reqs), _grabbing_size)
            # take new instances
            if _grabbing_size > 0 and len(self.waiting_req_list):
                _grab_list, self.waiting_req_list = self._select_policy(self.waiting_req_list, _grabbing_size)
                for rr in _grab_list:
                    rr.set_status(RequestStatus.PREFILL)  # get started!
                _prefill_reqs.extend(_grab_list)
                self.running_req_list.extend(_grab_list)
        # which phase
        assert (conf.prefill_batch_size <= 0 or len(_prefill_reqs) <= conf.prefill_batch_size) and len(self.running_req_list) <= conf.max_running_requests, "Strange error of exceeding size limits!"
        if _prefill_reqs:  # prefer prefill if there is
            self.last_time_prefill = True
            return MySchedulerBatch(reqs=_prefill_reqs, type=RequestStatus.PREFILL)
        elif self.running_req_list:  # do decoding
            self.last_time_prefill = False
            assert all(z.status == RequestStatus.DECODE for z in self.running_req_list), "Strange error of non-decode insts"
            return MySchedulerBatch(reqs=self.running_req_list.copy(), type=RequestStatus.DECODE)
        else:  # nothing to do!
            self.last_time_prefill = False
            return None

    # finish the current batch at the end of an iteration
    def finish_current_batch(self, batch):
        # check finished reqs
        _new_running_list = []
        for rr in self.running_req_list:
            if rr.status == RequestStatus.FINISHED:
                self.finished_req_list.append(rr)
            else:
                _new_running_list.append(rr)
        self.running_req_list = _new_running_list

    # --
    # instance selecting policy

    # simply according to the order in the list
    def _select_fcfs(self, wait_list, select_num: int):
        return wait_list[:select_num], wait_list[select_num:]

    # --
    def has_unfinished_reqs(self):
        return len(self.waiting_req_list) + len(self.running_req_list) > 0
