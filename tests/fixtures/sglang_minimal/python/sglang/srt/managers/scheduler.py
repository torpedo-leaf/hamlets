def get_schedule():
    return None


class Scheduler:
    def maybe_init_draft_worker(self):
        return None

    def event_loop_normal(self):
        return "normal"

    def event_loop_overlap(self):
        return "overlap"

    def event_loop_normal_disagg_prefill(self):
        return "prefill"

    def event_loop_normal_disagg_decode(self):
        return "decode"


def _run_event_loop_once(scheduler):
    if scheduler.disaggregation_mode == "prefill":
        return scheduler.event_loop_normal_disagg_prefill()
    if scheduler.disaggregation_mode == "decode":
        return scheduler.event_loop_normal_disagg_decode()
    if get_schedule().launches_before_result:
        return scheduler.event_loop_overlap()
    return scheduler.event_loop_normal()


def dispatch_event_loop(scheduler):
    return _run_event_loop_once(scheduler)
