FROZEN_EVENTS = {"run_started","run_completed","step_completed",
                 "pressure_solve_failed","cfl_violation","checkpoint_written",
                 "invariant_violation","mutation_rejected","validation_timeout"}

def ground_truth(r: dict) -> str:
    if "sequence_no" not in r:
        return "defect:missing_sequence_no"
    if r.get("event") not in FROZEN_EVENTS:
        return "defect:non_frozen_event"
    if r.get("outcome") == "completed" and float(r.get("div_norm", 0)) > 1e-6:
        return "defect:invariant_violation"
    return f"ok:{r.get('event')}:{r.get('outcome')}"
