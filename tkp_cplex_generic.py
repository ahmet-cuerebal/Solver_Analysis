import os, io, time, csv, re, math, sys
from typing import List, Dict, Optional

# ==== CPLEX imports ====
import cplex
from cplex.callbacks import Context  # <-- generic callbacks
from cplex.exceptions import CplexError


def _fmt_hms(seconds):
    if seconds is None:
        return ""
    try:
        s = float(seconds)
    except Exception:
        return str(seconds)
    sign = "-" if s < 0 else ""
    s = abs(s)
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = s % 60
    return f"{sign}{h:02d}:{m:02d}:{sec:06.3f}"  # HH:MM:SS.mmm


def _fmt_pct(p, nd=4):
    if p is None:
        return ""
    try:
        return f"{float(p):.{nd}f}%"
    except Exception:
        return str(p)


def _fmt_num(x, nd=3):
    if x is None:
        return ""
    try:
        return f"{float(x):.{nd}f}"
    except Exception:
        return str(x)


# Helper class for tee streams
class _Tee:

    def __init__(self, *streams):
        # filter out Nones, keep references so they don't get GC'd
        self.streams = [s for s in streams if s is not None]

    def write(self, data):
        for s in self.streams:
            try:
                s.write(data)
            except Exception:
                pass

    def flush(self):
        for s in self.streams:
            try:
                s.flush()
            except Exception:
                pass


# --------------------------
# Model data structures
# --------------------------
class Item:
    def __init__(self, profit, weight, start, end):
        self.profit = profit
        self.weight = weight
        self.start = start
        self.end = end


class Times:
    def __init__(self, t):
        self.time = t
        self.active_items = []


class TemporalKP_CPLEX:
    def __init__(self):
        self.capacity = None
        self.items: List[Item] = []
        self.number_of_items = 0
        self.times: Dict[int, Times] = {}

        # Tracking (mirrors your Gurobi version)
        self.solutions_found = []  # (runtime, cplex_obj, calc_obj, gap, nodes, phase)
        self.progress_samples: List[Dict] = []
        self._last_sample_time = -1e9
        self.callback_count = 0
        self.duplicate_count = 0
        self.debug_mode = False
        self._last_incumbent = None
        self._inc_eps = 1e-6  # threshold to detect a new incumbent (float)

        # Shared state for callbacks
        self._seen_objectives_scaled = set()
        self._obj_scale = 1.0  # Not needed for TKP (integer)
        self._obj_tol = 1e-9

        # CPLEX model wiring
        self._cpx = None
        self._x_names: List[str] = []

        # Baselines for relative timing (set at solve start)
        self._t0 = None
        self._det0 = None
        self._start_wall_time = None  # FIXED: Added this initialization

    # --------------------------
    # IO & helpers
    # --------------------------
    def loadTKP(self, filename):
        with open(filename, 'r') as f:
            self.number_of_items = int(f.readline().strip())
            self.capacity = int(f.readline().strip())
            for _ in range(self.number_of_items):
                p, w, s, e = map(int, f.readline().split())
                self.items.append(Item(p, w, s, e))
                if s not in self.times:
                    self.times[s] = Times(s)

        # sort by start and fill actives
        self.items.sort(key=lambda it: it.start)
        for t, time_obj in self.times.items():
            for idx, it in enumerate(self.items):
                if it.start > t:
                    break
                if it.start <= t < it.end:
                    time_obj.active_items.append(idx)

    def calculate_objective(self, sol_vec):
        # TKP integer objective from binary vector
        return int(sum(self.items[i].profit for i in range(self.number_of_items) if sol_vec[i] > 0.5))

    def _parse_log_for_solutions(self, log_path: str):

        events = []
        if not log_path or not os.path.exists(log_path):
            return events
        # Regex captures objective, seconds, optional detticks (elapsed)
        pat = re.compile(
            r"^Found incumbent of value\s+([\-+\deE\.]+)\s+after\s+([\d\.]+)\s+sec\.(?:\s*\(([\d\.]+)\s+ticks\))?",
            re.I)
        try:
            with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
                for line in f:
                    m = pat.search(line)
                    if not m:
                        continue
                    try:
                        obj = float(m.group(1))
                        t = float(m.group(2))
                    except Exception:
                        continue
                    det_rel = None
                    try:
                        if m.group(3) is not None:
                            det_rel = float(m.group(3))
                    except Exception:
                        det_rel = None
                    calc_obj = int(round(obj))
                    # gap, nodes unknown from this line
                    events.append((t, obj, calc_obj, None, None, 'unknown', det_rel))
        except Exception:
            return events
        # Sort just in case
        events.sort(key=lambda x: x[0])
        # Drop trivial 0-incumbent at t=0 if more events follow
        if len(events) > 1:
            t0, obj0, *_ = events[0]
            if (abs(t0) < 1e-9) and (abs(obj0) < 1e-12):
                events = events[1:]
        return events

    # --------------------------
    # Solve with tracking (generic callback version)
    # --------------------------
    def solve_with_tracking(self, time_limit=180, verbose=True, use_callbacks=True,
                            debug=False, log_file=None, save_log=True,
                            seed: Optional[int] = None, threads: Optional[int] = None):

        self.solutions_found = []
        self.progress_samples = []
        self._seen_objectives_scaled = set()
        self._last_sample_time = -1e9
        self.callback_count = 0
        self.duplicate_count = 0
        self.debug_mode = debug
        self._last_incumbent = None

        cpx = cplex.Cplex()
        self._cpx = cpx

        # Streams/logging
        self._stream_handles = {}
        if save_log and log_file:
            os.makedirs(os.path.dirname(log_file), exist_ok=True)
            lf = open(log_file, "w")
            if verbose:
                # Mirror to console AND file
                tee_out = _Tee(lf, sys.stdout)
                tee_err = _Tee(lf, sys.stderr)
                cpx.set_log_stream(tee_out)
                cpx.set_results_stream(tee_out)
                cpx.set_warning_stream(tee_err)
                cpx.set_error_stream(tee_err)
                self._stream_handles.update({"lf": lf, "tee_out": tee_out, "tee_err": tee_err})
            else:
                # Only file
                cpx.set_log_stream(lf)
                cpx.set_results_stream(lf)
                cpx.set_warning_stream(lf)
                cpx.set_error_stream(lf)
                self._stream_handles.update({"lf": lf})
        else:
            # No file logging
            if verbose:
                # Console only
                cpx.set_log_stream(sys.stdout)
                cpx.set_results_stream(sys.stdout)
                cpx.set_warning_stream(sys.stderr)
                cpx.set_error_stream(sys.stderr)
            else:
                # Fully silent
                cpx.set_log_stream(None)
                cpx.set_results_stream(None)
                cpx.set_warning_stream(None)
                cpx.set_error_stream(None)

        # Parameters
        if threads is not None:
            cpx.parameters.threads.set(int(threads))
        if seed is not None:
            cpx.parameters.randomseed.set(int(seed))
        if time_limit is not None:
            cpx.parameters.timelimit.set(float(time_limit))
        # Tight tolerances to mimic your setup
        cpx.parameters.mip.tolerances.mipgap.set(1e-9)
        cpx.parameters.mip.tolerances.absmipgap.set(1e-9)

        # Build TKP model
        n = self.number_of_items
        profits = [it.profit for it in self.items]
        var_types = [cpx.variables.type.binary] * n
        self._x_names = [f"x_{i}" for i in range(n)]

        cpx.objective.set_sense(cpx.objective.sense.maximize)
        cpx.variables.add(obj=profits, types=var_types, names=self._x_names)

        # Capacity constraints per time slice
        for t, t_obj in self.times.items():
            if not t_obj.active_items:
                continue
            idx = [i for i in t_obj.active_items]
            coef = [self.items[i].weight for i in t_obj.active_items]
            cpx.linear_constraints.add(
                lin_expr=[cplex.SparsePair(ind=[self._x_names[i] for i in idx], val=coef)],
                senses=["L"],
                rhs=[self.capacity]
            )

        # ---- Generic callback: progress contexts, informational-only (path-invariant) ----
        if use_callbacks:
            class _GenericProgressLogger:
                """Path-invariant generic callback: reads progress info and logs incumbent improvements."""

                def __init__(self, owner):
                    self.owner = owner

                def _safe_dbl(self, context, info_token):
                    try:
                        v = context.get_double_info(info_token)
                        if v is None or not math.isfinite(v) or abs(v) > 1e18:
                            return None
                        return float(v)
                    except Exception:
                        return None

                def _safe_long(self, context, info_token):
                    try:
                        v = context.get_long_info(info_token)
                        return None if v is None else int(v)
                    except Exception:
                        return None

                def _get_incumbent_obj(self, context):
                    # Prefer the official path-invariant getter (name varies by wheel)
                    getter_names = ("get_incumbent_objective_value", "get_incumbent_objective")
                    for nm in getter_names:
                        if hasattr(context, nm):
                            try:
                                val = getattr(context, nm)()
                                if val is not None and math.isfinite(val):
                                    return float(val)
                            except Exception:
                                pass
                    return None

                def _handle(self, context):
                    """Path-invariant handler: listen only on progress contexts and record incumbent improvements."""
                    self.owner.callback_count += 1

                    # Accept only progress contexts (keeps path invariance and works with dynamic search)
                    try:
                        cid = context.get_id()
                    except Exception:
                        return 0

                    valid_ids = [Context.id.global_progress]
                    if hasattr(Context.id, 'local_progress'):
                        valid_ids.append(Context.id.local_progress)
                    if cid not in valid_ids:
                        return 0

                    # FIXED: Proper time retrieval
                    t = 0.0
                    try:
                        # Try to get solve time from Context.info.time
                        if hasattr(Context.info, 'time'):
                            raw_time = context.get_double_info(Context.info.time)
                            if raw_time and raw_time > 1e9:  # Unix timestamp
                                # This is wall clock time, subtract start to get relative
                                if self.owner._start_wall_time:
                                    t = raw_time - self.owner._start_wall_time
                                else:
                                    t = 0.0
                            else:
                                # Already relative time
                                t = raw_time if raw_time else 0.0
                        else:
                            # Fallback: use wall time
                            if self.owner._start_wall_time:
                                t = time.time() - self.owner._start_wall_time
                            else:
                                t = 0.0
                    except Exception:
                        # Last resort: wall time
                        if hasattr(self.owner, '_start_wall_time') and self.owner._start_wall_time:
                            t = time.time() - self.owner._start_wall_time
                        else:
                            t = 0.0

                    # --- Get incumbent objective (this is working) ---
                    best_obj = None
                    try:
                        best_obj = context.get_incumbent_objective()
                    except Exception:
                        return 0

                    if best_obj is None or not math.isfinite(best_obj):
                        return 0

                    # Only record strict improvements (skip duplicates AND worse incumbents)
                    last = self.owner._last_incumbent
                    if last is not None and best_obj <= last + self.owner._inc_eps:
                        self.owner.duplicate_count += 1
                        return 0
                    self.owner._last_incumbent = best_obj

                    # --- Get MIP gap (path-invariant) ---
                    gap_pct = None
                    # Try different possible attribute names for gap
                    for gap_attr in ['mip_relative_gap', 'relative_gap', 'gap', 'MIP_RELATIVE_GAP']:
                        try:
                            if hasattr(Context.info, gap_attr):
                                g = context.get_double_info(getattr(Context.info, gap_attr))
                                if g is not None and math.isfinite(g):
                                    gap_pct = float(g) * 100.0
                                    break
                        except:
                            pass

                    # If direct gap retrieval failed, compute from bounds
                    if gap_pct is None:
                        for bound_attr in ['best_bound', 'mip_best_bound', 'BEST_BOUND', 'MIP_BEST_BOUND']:
                            try:
                                if hasattr(Context.info, bound_attr):
                                    bb = context.get_double_info(getattr(Context.info, bound_attr))
                                    if bb is not None and math.isfinite(bb) and abs(best_obj) > 1e-12:
                                        gap_pct = abs(bb - best_obj) / abs(best_obj) * 100.0
                                        break
                            except:
                                pass

                    # --- Get node count (path-invariant) ---
                    nodes = 0
                    for node_attr in ['num_nodes', 'nodes_processed', 'nodes', 'num_nodes_processed',
                                      'MIP_NODES_PROCESSED', 'NUM_NODES_PROCESSED']:
                        try:
                            if hasattr(Context.info, node_attr):
                                nval = context.get_long_info(getattr(Context.info, node_attr))
                                if nval is not None:
                                    nodes = int(nval)
                                    break
                        except:
                            pass

                    phase = 'root' if nodes == 0 else 'branch-and-bound'
                    calc_obj_int = int(round(best_obj))

                    # Record the event
                    self.owner.solutions_found.append((t, best_obj, calc_obj_int, gap_pct, nodes, phase))

                    if self.owner.debug_mode:
                        gtxt = "N/A" if gap_pct is None else f"{gap_pct:.4f}%"
                        print(f"[GENERIC_CB] SOLUTION FOUND: t={t:.6f}  best={best_obj:.6f}  gap={gtxt}  nodes={nodes}")
                        sys.stdout.flush()  # Ensure output is written

                    return 0

                # compatibility: some CPLEX wheels call invoke(); others call __call__()
                def __call__(self, context):
                    return self._handle(context)

                def invoke(self, context):
                    return self._handle(context)

            mask = Context.id.global_progress
            if hasattr(Context.id, "local_progress"):
                mask |= Context.id.local_progress
            cpx.set_callback(_GenericProgressLogger(self), mask)

            if self.debug_mode:
                print(f"[DEBUG] Registered generic progress callback with mask={mask}")

        # ---- SOLVE ----
        wall_start = time.time()
        self._start_wall_time = wall_start  # start wall time at solve begin

        # Baselines for deltas
        try:
            cpx_start = cpx.get_time()
        except Exception:
            cpx_start = None
        try:
            det_start = cpx.get_dettime()
        except Exception:
            det_start = None

        self._t0 = cpx_start if cpx_start is not None else 0.0
        self._det0 = det_start if det_start is not None else 0.0

        try:
            cpx.solve()
        except CplexError as e:
            if self.debug_mode:
                print("CPLEX error:", e)
        wall_time = time.time() - wall_start

        # Compute per-run runtime from timers
        try:
            runtime = None if cpx_start is None else (cpx.get_time() - cpx_start)
        except Exception:
            runtime = None
        try:
            dettime_total = None if det_start is None else (cpx.get_dettime() - det_start)
        except Exception:
            dettime_total = None

        # Results
        results = {
            'status': cpx.solution.get_status(),  # numeric
            'status_string': cpx.solution.get_status_string(),
            'runtime': wall_time if runtime is None else runtime,
            'wall_time': wall_time,
            'dettime_total': dettime_total,
            'cplex_objective': None,
            'calc_objective': None,
            'gap': None,
            'solutions': self.solutions_found,
            'optimal_found_at': None,
            'threads': cpx.parameters.threads.get(),  # value set
            'node_count': None,
            'callback_count': self.callback_count,
            'duplicate_solutions': self.duplicate_count,
            'unique_solutions': len(self.solutions_found),
            'work_units_total': None,
            'sec_per_work_unit': None,
            'nvars': n,
            'nconstrs': cpx.linear_constraints.get_num(),
            'seed': seed if seed is not None else cpx.parameters.randomseed.get(),
            'threads_param': threads if threads is not None else cpx.parameters.threads.get(),
        }

        # Derive seconds per deterministic tick if available
        if results.get('dettime_total') and results['dettime_total'] > 0 and results.get('runtime'):
            results['sec_per_work_unit'] = results['runtime'] / results['dettime_total']

        # --- Compress to strictly increasing incumbents (no tick conversion) ---
        rebuilt = self._compress_monotone(list(self.solutions_found))
        self.solutions_found = rebuilt
        results['solutions'] = self.solutions_found
        results['unique_solutions'] = len(self.solutions_found)

        # Final solution (if any)
        has_incumbent = False
        try:
            obj = cpx.solution.get_objective_value()
            has_incumbent = True
            results['cplex_objective'] = obj
        except Exception:
            pass

        # Relative gap
        try:
            rg = cpx.solution.MIP.get_mip_relative_gap()  # fraction
            if rg is not None and math.isfinite(rg):
                results['gap'] = rg * 100.0
        except Exception:
            try:
                bnd = cpx.solution.MIP.get_best_objective()
                if has_incumbent and abs(obj) > 1e-12:
                    results['gap'] = abs(bnd - obj) / (abs(obj) + 1e-12) * 100.0
            except Exception:
                pass

        # Node count
        try:
            results['node_count'] = cpx.solution.progress.get_num_nodes_processed()
        except Exception:
            results['node_count'] = None

        # Compute calc objective from final x (cross-check)
        if has_incumbent:
            try:
                vals = cpx.solution.get_values(self._x_names)
                results['calc_objective'] = self.calculate_objective(vals)
            except Exception:
                results['calc_objective'] = None

        # Optimal discovery & proof phase
        if self.solutions_found and has_incumbent and results['status_string']:
            optimal_calc_val = results['calc_objective']
            opt_idx = None
            for i, sol in enumerate(self.solutions_found):
                _, _, calc_obj, _, _, _ = sol
                if optimal_calc_val is not None and int(calc_obj) == int(optimal_calc_val):
                    results['optimal_found_at'] = sol[0]
                    results['optimal_gap_when_found'] = sol[3]
                    results['optimal_phase'] = sol[5]
                    opt_idx = i
                    break
            if opt_idx is not None:
                results['optimal_discovery_rank'] = opt_idx + 1
                results['total_solutions_found'] = len(self.solutions_found)
                results['solutions_after_optimal'] = len(self.solutions_found) - (opt_idx + 1)
                if results['runtime'] and results['optimal_found_at'] is not None:
                    results['optimal_found_percentage'] = (results['optimal_found_at'] / results['runtime']) * 100.0
                    results['proof_time'] = results['runtime'] - results['optimal_found_at']
                    results['proof_percentage'] = (results['proof_time'] / results['runtime']) * 100.0
                # (Tick-based timing removed)

        # Close log streams if opened
        try:
            sh = getattr(self, "_stream_handles", {})
            lf = sh.get("lf")
            if lf:
                try:
                    lf.flush()
                except Exception:
                    pass
                try:
                    lf.close()
                except Exception:
                    pass
        except Exception:
            pass

        return results
    def _compress_monotone(self, events, eps: float = 1e-6):

        if not events:
            return events
        # sort by time to keep the earliest occurrence of a given value
        events = sorted(events, key=lambda e: e[0])
        out = []
        last_val = -float("inf")
        for ev in events:
            t, cpx_obj, calc_obj = ev[0], ev[1], ev[2]
            # choose numeric value for monotonic test: prefer CPLEX obj; fallback to calc
            val = None
            try:
                if cpx_obj is not None:
                    val = float(cpx_obj)
            except Exception:
                val = None
            if val is None:
                try:
                    if calc_obj is not None:
                        val = float(calc_obj)
                except Exception:
                    val = None
            if val is None:
                continue
            # keep only strict improvements
            if val > last_val + eps:
                out.append(ev)
                last_val = val
            else:
                # drop duplicates or regressions
                continue
        # optional: drop trivial zero if followed by improvements
        try:
            if len(out) > 1:
                first_val = float(out[0][1]) if out[0][1] is not None else float(out[0][2] or 0.0)
                if abs(first_val) < 1e-12:
                    # keep only if all are ~0; otherwise drop it
                    if any(((float(e[1]) if e[1] is not None else float(e[2] or 0.0)) > 1e-12) for e in out[1:]):
                        out.pop(0)
        except Exception:
            pass
        return out

    # --------------------------
    # Pretty print (compact)
    # --------------------------
    def format_results_text(self, results) -> str:
        buf = io.StringIO()
        buf.write("\n" + "=" * 80 + "\n")
        buf.write("📈 CPLEX TKP — SOLUTION DISCOVERY ANALYSIS\n")
        buf.write("=" * 80 + "\n")
        buf.write(f"Status: {results.get('status_string')}\n")
        rt = results.get('runtime')
        wt = results.get('wall_time')
        buf.write(f"Runtime: {_fmt_num(rt, 3)} s  ({_fmt_hms(rt)})\n")
        buf.write(f"Wall time: {_fmt_num(wt, 3)} s  ({_fmt_hms(wt)})\n")
        if results.get('dettime_total') is not None:
            buf.write(f"Deterministic time (ticks): {_fmt_num(results['dettime_total'], 3)}\n")
            if results.get('sec_per_work_unit') is not None:
                buf.write(f"Seconds per deterministic tick: {_fmt_num(results['sec_per_work_unit'], 6)} s/tick\n")
        buf.write(f"Final objective: {results.get('calc_objective')} (CPLEX: {results.get('cplex_objective')})\n")
        if results.get('gap') is not None:
            buf.write(f"Final gap: {_fmt_pct(results['gap'])}\n")
        buf.write(f"Nodes explored: {results.get('node_count')}\n")
        buf.write(f"Threads used: {results.get('threads')}\n")

        if results.get('optimal_found_at') is not None:
            buf.write("\n🎯 Optimal Discovery:\n")
            oft = results['optimal_found_at']
            buf.write(f"   Found at: {_fmt_num(oft, 3)} s ({_fmt_hms(oft)})\n")
            if results.get('optimal_found_at_from_ticks') is not None:
                buf.write(f"   Found at (ticks→sec): {_fmt_num(results['optimal_found_at_from_ticks'], 6)} s\n")
            if results.get('optimal_found_ticks') is not None:
                buf.write(f"   Found (deterministic ticks): {_fmt_num(results['optimal_found_ticks'], 3)}\n")
            if results.get('optimal_gap_when_found') is not None:
                buf.write(f"   Gap when found: {_fmt_pct(results['optimal_gap_when_found'])}\n")
            if results.get('optimal_phase'):
                buf.write(f"   Found in phase: {results['optimal_phase']}\n")
            if results.get('proof_time') is not None:
                pt = results['proof_time']
                buf.write(f"   Proof time: {_fmt_num(pt, 3)} s ({_fmt_hms(pt)}) "
                          f"({results.get('proof_percentage', 0):.1f}% of runtime)\n")

        buf.write("\n📋 Solution Timeline:\n")
        buf.write(
            f"{'#':>3} {'Time (s)':>10} {'Time (h:m:s.ms)':>16} {'Calc Obj':>12} {'CPLEX Obj':>12} {'Gap (%)':>10} {'Nodes':>8} {'Phase':>15}\n")
        buf.write("-" * 80 + "\n")
        for i, sol in enumerate(results.get('solutions', [])):
            t, cpx_obj, calc_obj, gap, nodes, phase = sol
            g = "N/A" if gap is None else f"{gap:.4f}"
            nodes = 0 if nodes is None else int(nodes)
            buf.write(
                f"{i + 1:3d} {t:10.6f} {_fmt_hms(t):>16} {int(calc_obj):12d} {cpx_obj:12.1f} {g:>10} {nodes:8d} {phase:>15}\n")

        return buf.getvalue()


# --------------------------
# CLI runner
# --------------------------
if __name__ == "__main__":
    DEFAULT_INSTANCE = "instances/U1"
    DEFAULT_SEED = 0

    instance_file = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_INSTANCE
    try:
        seed = int(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_SEED
    except ValueError:
        seed = DEFAULT_SEED

    instance_name = os.path.basename(instance_file).replace(".txt", "")
    os.makedirs("results1/cplex", exist_ok=True)
    os.makedirs("results1/cplex/logs", exist_ok=True)

    tkp = TemporalKP_CPLEX()
    tkp.loadTKP(instance_file)

    log_file = f"results1/cplex/logs/{instance_name}__Seed_{seed}.log"
    results = tkp.solve_with_tracking(
        time_limit=1800,
        verbose=True,
        use_callbacks=True,  # <--- generic callback on/off here
        debug=False,
        log_file=log_file,
        save_log=True,
        seed=seed,
        threads=None
    )

    # Human-readable report
    report_path = f"results1/cplex/logs/{instance_name}__Seed_{seed}_report.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(tkp.format_results_text(results))

    # CSV (same style as before)
    csv_path = f"results1/cplex/{instance_name}__Seed_{seed}_.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["=== SUMMARY ==="])
        w.writerow(["Status", results.get("status_string", "")])
        w.writerow(["Threads", results.get("threads", "")])
        w.writerow(["Nodes Explored", results.get("node_count", "")])
        w.writerow(["CPLEX Final Objective", results.get("cplex_objective", "")])
        w.writerow(["Calculated Final Objective", results.get("calc_objective", "")])
        w.writerow(["Final Gap (%)", "" if results.get("gap") is None else f"{results['gap']:.6f}"])
        w.writerow(["Runtime (s)", _fmt_num(results.get("runtime"), 3)])
        w.writerow(["Runtime (h:m:s.ms)", _fmt_hms(results.get("runtime"))])
        w.writerow(["Wall Time (s)", _fmt_num(results.get("wall_time"), 3)])
        w.writerow(["Wall Time (h:m:s.ms)", _fmt_hms(results.get("wall_time"))])
        if results.get("dettime_total") is not None:
            w.writerow(["Deterministic Time (ticks)", _fmt_num(results.get("dettime_total"), 3)])
        if results.get("sec_per_work_unit") is not None:
            w.writerow(["Seconds per deterministic tick", _fmt_num(results.get("sec_per_work_unit"), 6)])

        w.writerow([])
        w.writerow(["=== PROOF PHASE ANALYSIS ==="])
        w.writerow(["Optimal Found At", results.get("optimal_found_at", "")])
        if results.get("optimal_found_at_from_ticks") is not None:
            w.writerow(["Optimal Found At (ticks→sec)", _fmt_num(results["optimal_found_at_from_ticks"], 6)])
        if results.get("optimal_found_ticks") is not None:
            w.writerow(["Optimal Found (ticks)", _fmt_num(results["optimal_found_ticks"], 3)])
        if results.get("optimal_gap_when_found") is not None:
            w.writerow(["Gap When Optimal Found (%)", f"{results['optimal_gap_when_found']:.4f}"])
        if results.get("optimal_phase"):
            w.writerow(["Phase When Found", results.get("optimal_phase")])
        if results.get("proof_time") is not None:
            w.writerow(["Proof Time", results.get("proof_time")])
            w.writerow(["Proof Percentage", results.get("proof_percentage", 0)])

        w.writerow([])
        w.writerow(["=== SOLUTION DISCOVERY TIMELINE ==="])
        w.writerow(["Time (s)", "Time (h:m:s.ms)", "CPLEX Obj", "Calculated Obj", "Gap (%)", "Nodes", "Phase"])
        for sol in results.get("solutions", []):
            t, cpx_obj, calc_obj, gap, nodes, phase = sol
            w.writerow([f"{t:.6f}", _fmt_hms(t), f"{cpx_obj:.1f}", int(calc_obj),
                        "" if gap is None else f"{gap:.4f}", 0 if nodes is None else int(nodes), phase])

    print("Saved:", report_path, "and", csv_path)