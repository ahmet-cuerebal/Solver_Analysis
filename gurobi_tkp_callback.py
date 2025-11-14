import time
import csv
import re
import os
from gurobipy import Model, GRB, quicksum
from datetime import datetime
from typing import List, Dict, Optional
import io

# Helper: Extract only the last Gurobi session in a log (for multi-session logs)
def _extract_last_gurobi_session(content: str) -> str:

    try:
        import re
        pattern = re.compile(r'^\s*Gurobi .* logging started .*\n', re.MULTILINE)
        matches = list(pattern.finditer(content))
        if matches:
            start = matches[-1].start()
            return content[start:].lstrip()
        return content
    except Exception:
        return content


class Item:
    def __init__(self, profit, weight, start, end):
        self.profit = profit
        self.weight = weight
        self.start = start
        self.end = end


class Times:
    def __init__(self, time):
        self.time = time
        self.active_items = []


class TemporalKP:
    def __init__(self):
        self.capacity = None
        self.items = []
        self.number_of_items = 0
        self.times = {}

        # Solution tracking
        self.solutions_found = []  # List of (time, gurobi_obj, calc_obj, gap, nodes) tuples
        self.start_time = None
        self.callback_count = 0
        self.duplicate_count = 0
        self.debug_mode = False

        # Progress sampling (lightweight MIP callback sampling)
        self.progress_samples: List[Dict] = []
        self._last_sample_time: float = -1e9

    def loadTKP(self, filename):
        """Load temporal knapsack problem instance"""
        with open(filename, 'r') as file:
            self.number_of_items = int(file.readline().strip())
            self.capacity = int(file.readline().strip())

            for _ in range(self.number_of_items):
                profit, weight, start, end = map(int, file.readline().split())
                self.items.append(Item(profit, weight, start, end))
                if start not in self.times:
                    self.times[start] = Times(start)

            # Populate active_items
            self.items.sort(key=lambda item: item.start)
            for t, time_obj in self.times.items():
                for i, item in enumerate(self.items):
                    if item.start > t:
                        break
                    if item.start <= t < item.end:
                        time_obj.active_items.append(i)

    def calculate_objective(self, solution_vector):
        """Calculate objective value from solution vector"""
        return int(sum(self.items[i].profit for i in range(self.number_of_items) if solution_vector[i] > 0.5))

    def parse_gurobi_log(self, log_file):
        """Parse Gurobi log for incumbent/heuristic solutions with times.
        Returns a list of dicts: {time, objective, source, [nodes],[bound],[gap]}.
        """
        log_solutions = []
        if not os.path.exists(log_file):
            return log_solutions

        try:
            with open(log_file, 'r') as f:
                content = f.read()
            # Keep only the last session to avoid duplicates from previous runs
            content = _extract_last_gurobi_session(content)

            # Pattern A: Standard incumbent lines (H or *) with time at end
            # Example: H    40    48                    29963.000000 30058.2774  0.32%   90.3    0s
            pat_inc = re.compile(
                r'^(?P<mark>[H\*])\s*\d+\s+\d+\s+([\-+eE0-9\.]+)\s+([\-+eE0-9\.]+)\s+([\d\.]+)%\s+\S+\s+([\d\.]+)s',
                re.MULTILINE
            )

            # Pattern B: Found heuristic solution (no time printed in that line)
            # Example: Found heuristic solution: objective 17740.000000
            pat_heur = re.compile(
                r'Found heuristic solution: objective\s+([\d\.\-]+)',
                re.MULTILINE
            )

            # Collect raw hits
            raw = []
            for m in pat_inc.finditer(content):
                mark = m.group('mark')
                obj = float(m.group(2))
                bound = float(m.group(3))
                gap = float(m.group(4))
                t = float(m.group(5))
                mechanism = 'heuristic' if mark == 'H' else 'node'
                raw.append({'time': t, 'objective': obj, 'bound': bound, 'gap': gap, 'source': 'incumbent', 'mechanism': mechanism})

            for m in pat_heur.finditer(content):
                obj = float(m.group(1))
                raw.append({'time': 0.0, 'objective': obj, 'source': 'heuristic', 'mechanism': 'heuristic'})

            # De-duplicate by rounded objective (TKP uses integers)
            seen = set()
            for s in sorted(raw, key=lambda x: x.get('time', 0.0)):
                key = int(round(s['objective']))
                if key not in seen:
                    seen.add(key)
                    log_solutions.append({
                        'time': s.get('time', 0.0),
                        'objective': s['objective'],
                        'bound': s.get('bound'),
                        'gap': s.get('gap'),
                        'source': s.get('source'),
                        'mechanism': s.get('mechanism')
                    })

            if self.debug_mode:
                counts = {}
                for s in log_solutions:
                    counts[s['source']] = counts.get(s['source'], 0) + 1
                # print("\n🔍 Log parsing debug:")
                # for src, cnt in counts.items():
                #     print(f"   {src}: {cnt} solutions")

        except Exception as e:
            # print(f"Error parsing log: {e}")
            import traceback; traceback.print_exc()

        return log_solutions

    def parse_gurobi_metadata(self, log_file) -> Dict[str, Optional[str]]:
        """Extract version, presolve reductions, root relaxation objective, and cutting planes from the log."""
        meta: Dict[str, Optional[str]] = {
            'gurobi_version': None,
            'cpu_model': None,
            'root_relax_obj': None,
            'presolve_rows_removed': None,
            'presolve_cols_removed': None,
            'cuts': {}
        }
        if not os.path.exists(log_file):
            return meta
        try:
            with open(log_file, 'r') as f:
                content = f.read()
            # Restrict to the last session for consistent metadata
            content = _extract_last_gurobi_session(content)

            # Version and CPU (first lines)
            m = re.search(r'Gurobi Optimizer version\s+([\d\.]+)', content)
            if m:
                meta['gurobi_version'] = m.group(1)
            m = re.search(r'CPU model:\s*(.*)', content)
            if m:
                meta['cpu_model'] = m.group(1).strip()

            # Presolve removals
            m = re.search(r'Presolve removed\s+(\d+)\s+rows and\s+(\d+)\s+columns', content)
            if m:
                meta['presolve_rows_removed'] = int(m.group(1))
                meta['presolve_cols_removed'] = int(m.group(2))

            # Root relaxation objective
            m = re.search(r'Root relaxation: objective\s+([\d\.eE\+\-]+)', content)
            if m:
                try:
                    meta['root_relax_obj'] = float(m.group(1))
                except:
                    meta['root_relax_obj'] = m.group(1)

            # Cutting planes block
            cuts_block = re.search(r'Cutting planes:(.*?)\n\n', content, re.DOTALL)
            if cuts_block:
                cuts = {}
                for line in cuts_block.group(1).splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    m = re.match(r'([A-Za-z0-9 ]+):\s*(\d+)', line)
                    if m:
                        cuts[m.group(1).strip()] = int(m.group(2))
                meta['cuts'] = cuts

        except Exception as e:
            pass
            # print(f"Error parsing metadata: {e}")
        return meta

    def solve_with_tracking(self, time_limit=180, verbose=True, use_callbacks=True,
                           debug=False, log_file=None, save_log=True,
                           seed: Optional[int] = None, threads: Optional[int] = None,
                           sample_progress: bool = False, progress_sample_interval: float = 1.0,
                           progress_max_time: Optional[float] = None, debug_log_max_lines: Optional[int] = None,
                        heuristics: Optional[float] = None, mipfocus: Optional[int] = None):

        # Reset solution tracking
        self.solutions_found = []
        self.start_time = time.time()
        self.callback_count = 0
        self.duplicate_count = 0
        self.debug_mode = debug


        model = Model("TemporalKnapsack")

        # Optional reproducibility parameters (keep Gurobi defaults unless provided)
        if threads is not None:
            model.Params.Threads = int(threads)
        if seed is not None:
            model.Params.Seed = int(seed)

        # Set up logging
        if save_log and log_file:
            try:
                os.makedirs(os.path.dirname(log_file), exist_ok=True)
                if os.path.exists(log_file):  # avoid multi-session concatenation
                    os.remove(log_file)
            except Exception:
                pass
            model.Params.LogFile = log_file

        if not verbose:
            try:
                model.Params.LogToConsole = 0  # preferred: silent console, keep file
            except AttributeError:
                model.Params.OutputFlag = 0
        model.Params.DisplayInterval = 1  #  controls how often lines are written

        # Variables
        x = model.addVars(self.number_of_items, vtype=GRB.BINARY, name="x")

        # Objective
        model.setObjective(
            quicksum(self.items[i].profit * x[i] for i in range(self.number_of_items)),
            GRB.MAXIMIZE
        )

        # Constraints
        for t, time_obj in self.times.items():
            if time_obj.active_items:
                model.addConstr(
                    quicksum(self.items[i].weight * x[i] for i in time_obj.active_items)
                    <= self.capacity,
                    name=f"cap_time_{t}"
                )

        # Parameters
        model.Params.TimeLimit = time_limit
        model.Params.MipGap = 1e-9  # Match default Gurobi tolerance
        model.Params.MIPGapAbs = 1e-9
        if heuristics is not None: model.Params.Heuristics = float(heuristics)
        if mipfocus is not None: model.Params.MIPFocus = int(mipfocus)

        # Store references in model for callback
        model._tkp = self
        model._x = x
        model._seen_objectives = set()  # Track unique objectives

        # Progress sampling configuration
        self.progress_samples = []
        self._last_sample_time = -1e9
        _progress_enabled = bool(sample_progress)
        _interval = float(progress_sample_interval)
        _max_t = float('inf') if progress_max_time is None else float(progress_max_time)

        # Callback function
        def solution_callback(model, where):
            if where == GRB.Callback.MIP:
                if _progress_enabled:
                    try:
                        t = model.cbGet(GRB.Callback.RUNTIME)
                        if t - self._last_sample_time >= _interval and t <= _max_t:
                            objbst = model.cbGet(GRB.Callback.MIP_OBJBST)
                            objbnd = model.cbGet(GRB.Callback.MIP_OBJBND)
                            nodes = int(model.cbGet(GRB.Callback.MIP_NODCNT))
                            gap = None
                            # Deterministic work units (seed-stable progress measure)
                            work_units = None
                            try:
                                work_units = model.cbGet(GRB.Callback.WORK)
                            except Exception:
                                pass
                            if objbst not in (None, 0) and objbnd not in (None,):
                                try:
                                    gap = abs(objbnd - objbst) / (abs(objbst) + 1e-12) * 100.0
                                except Exception:
                                    gap = None
                            self.progress_samples.append({'time': float(t), 'best': objbst, 'bound': objbnd, 'nodes': nodes, 'gap': gap, 'work': work_units, 'type': 'sample'})
                            self._last_sample_time = float(t)
                    except Exception:
                        pass
                return

            if where == GRB.Callback.MIPSOL:
                self.callback_count += 1
                # Gurobi reported values
                gurobi_obj = model.cbGet(GRB.Callback.MIPSOL_OBJ)
                runtime = model.cbGet(GRB.Callback.RUNTIME)
                # Additional info
                try:
                    best_bound = model.cbGet(GRB.Callback.MIPSOL_OBJBND)
                    best_obj = model.cbGet(GRB.Callback.MIPSOL_OBJBST)
                    node_count = int(model.cbGet(GRB.Callback.MIPSOL_NODCNT))
                except Exception:
                    best_bound = None
                    best_obj = gurobi_obj
                    node_count = 0
                # User-calculated objective (integer-safe)
                sol_vec = [model.cbGetSolution(model._x[i]) for i in range(self.number_of_items)]
                calc_obj = self.calculate_objective(sol_vec)
                # Gap
                gap = None
                if best_bound is not None and best_obj is not None and abs(best_obj) > 1e-12:
                    gap = abs(best_bound - best_obj) / abs(best_obj) * 100.0
                    if gap > 1e6:
                        gap = None
                # Deterministic work units at the moment of the MIPSOL event (if available)
                work_units = None
                try:
                    work_units = model.cbGet(GRB.Callback.WORK)
                except Exception:
                    pass
                # De-dup by integer objective
                if calc_obj in model._seen_objectives:
                    self.duplicate_count += 1
                    # if self.debug_mode:
                    #     pass
                        # print(f"  [Callback {self.callback_count}] Duplicate: calc_obj={calc_obj}")
                    return
                model._seen_objectives.add(calc_obj)
                # Is this an improvement?
                is_new_best = True
                for prev in self.solutions_found:
                    if len(prev) >= 3 and calc_obj <= prev[2]:
                        is_new_best = False
                        break
                if is_new_best:
                    phase = 'root' if node_count == 0 else 'branch-and-bound'
                    self.solutions_found.append((runtime, gurobi_obj, calc_obj, gap, node_count, phase))
                    # Add an event-aligned snapshot so the samples timeline contains the exact discovery time
                    try:
                        self.progress_samples.append({
                            'time': float(runtime),
                            'best': float(gurobi_obj),
                            'bound': best_bound,
                            'nodes': int(node_count),
                            'gap': gap,
                            'work': work_units,
                            'type': 'mipsol'
                        })
                    except Exception:
                        pass
                    if self.debug_mode:
                        gap_str = f"{gap:.4f}%" if gap is not None else "N/A"
                        print(f"  [Callback {self.callback_count}] New best: Gurobi={gurobi_obj:.1f}, Calc={calc_obj}, Gap={gap_str}, Nodes={node_count}, Phase={phase}, Time={runtime:.6f}s")
                elif self.debug_mode:
                    pass
                    # print(f"  [Callback {self.callback_count}] Not improvement: calc_obj={calc_obj}")


        # --- Snapshot key solver parameters for reproducibility/tuning comparison ---
        key_params = [
            'Heuristics', 'MIPFocus', 'Cuts', 'CutPasses', 'Presolve', 'PresolvePasses',
            'Symmetry', 'VarBranch', 'NodefileStart', 'Method', 'TimeLimit', 'Seed', 'Threads'
        ]
        params_snapshot = {}
        for pname in key_params:
            try:
                params_snapshot[pname] = getattr(model.Params, pname)
            except Exception:
                # Keep going if a parameter is not available on this platform/version
                pass
        model._params_snapshot = params_snapshot

        if use_callbacks:
            model.optimize(solution_callback)
        else:
            model.optimize()

        # Process results
        solve_time = time.time() - self.start_time

        # Get actual threads used
        try:
            import multiprocessing
            threads_used = model.Params.Threads
            if threads_used == 0:  # 0 means automatic - use all available
                threads_used = multiprocessing.cpu_count()
        except:
            threads_used = model.Params.Threads

        # Get final results
        results = {
            'status': model.Status,
            'runtime': model.Runtime,  # Gurobi's internal solver time (pure computation)
            'wall_time': solve_time,   # Total elapsed time from Python's perspective
            'gurobi_objective': None,
            'calc_objective': None,
            'gap': None,
            'solutions': self.solutions_found,
            'optimal_found_at': None,
            'threads': threads_used,
            'node_count': int(model.NodeCount) if hasattr(model, 'NodeCount') else 0,
            'simplex_iterations': int(model.IterCount) if hasattr(model, 'IterCount') else 0,
            'callback_count': self.callback_count,
            'duplicate_solutions': self.duplicate_count,
            'unique_solutions': len(self.solutions_found),
            'params': getattr(model, '_params_snapshot', {}),
        }

        # Deterministic work units (overall), if available
        try:
            results['work_units_total'] = model.Work
        except Exception:
            results['work_units_total'] = None

        # Compute seconds-per-work-unit (runtime divided by deterministic work units), if available
        try:
            wu = results.get('work_units_total')
            rt = results.get('runtime')
            if wu is not None and wu > 0 and rt is not None:
                results['sec_per_work_unit'] = rt / wu
            else:
                results['sec_per_work_unit'] = None
        except Exception:
            results['sec_per_work_unit'] = None

        # Attach progress samples (if any)
        if self.progress_samples:
            try:
                results['progress_samples'] = sorted(self.progress_samples, key=lambda s: (s.get('time', 0.0), s.get('type','')))
            except Exception:
                results['progress_samples'] = list(self.progress_samples)

        # Basic model size metadata
        try:
            results['nvars'] = int(model.NumVars)
            results['nconstrs'] = int(model.NumConstrs)
        except Exception:
            pass
        results['seed'] = int(seed) if seed is not None else model.Params.Seed
        results['threads_param'] = threads if threads is not None else model.Params.Threads

        if model.Status in (GRB.Status.OPTIMAL, GRB.Status.TIME_LIMIT):
            results['gurobi_objective'] = model.ObjVal
            results['gap'] = model.MipGap * 100.0

            # Calculate final objective ourselves
            final_solution = [x[i].X for i in range(self.number_of_items)]
            results['calc_objective'] = self.calculate_objective(final_solution)

            # If no callbacks, add the final solution
            if not use_callbacks and model.ObjVal is not None:
                final_gap = model.MipGap * 100.0
                final_phase = 'final'
                self.solutions_found = [(model.Runtime, model.ObjVal, results['calc_objective'], final_gap, int(model.NodeCount), final_phase)]
                results['solutions'] = self.solutions_found

            # Find when optimal was first discovered (using calculated objective)
            if self.solutions_found and model.Status == GRB.Status.OPTIMAL:
                optimal_calc_val = results['calc_objective']
                optimal_found_index = None
                optimal_gap_when_found = None

                for i, solution_tuple in enumerate(self.solutions_found):
                    if len(solution_tuple) == 6:
                        sol_time, gurobi_obj, calc_obj, sol_gap, nodes, phase = solution_tuple
                    else:  # Backward compatibility
                        sol_time, gurobi_obj, calc_obj, sol_gap, nodes = solution_tuple[:5]
                        phase = 'unknown'

                    if calc_obj == optimal_calc_val:  # Exact comparison for integers
                        results['optimal_found_at'] = sol_time
                        optimal_found_index = i
                        optimal_gap_when_found = sol_gap
                        results['optimal_gap_when_found'] = sol_gap
                        results['optimal_phase'] = phase
                        break

                # Add additional optimal discovery metrics
                if optimal_found_index is not None:
                    results['optimal_discovery_rank'] = optimal_found_index + 1  # 1-based rank
                    results['total_solutions_found'] = len(self.solutions_found)
                    results['solutions_after_optimal'] = len(self.solutions_found) - (optimal_found_index + 1)

                    # Calculate percentage of search time when optimal was found
                    if results['runtime'] > 0:
                        results['optimal_found_percentage'] = (results['optimal_found_at'] / results['runtime']) * 100
                        results['proof_time'] = results['runtime'] - results['optimal_found_at']
                        results['proof_percentage'] = (results['proof_time'] / results['runtime']) * 100
                    else:
                        results['optimal_found_percentage'] = 0
                        results['proof_time'] = 0
                        results['proof_percentage'] = 0

                    # Check if optimal was found early (first 25% of solutions)
                    if optimal_found_index < len(self.solutions_found) * 0.25:
                        results['optimal_found_early'] = True
                    else:
                        results['optimal_found_early'] = False

        # Compare with log if available
        if save_log and log_file and os.path.exists(log_file):
            log_solutions = self.parse_gurobi_log(log_file)
            results['log_solutions'] = log_solutions
            results['log_solution_count'] = len(log_solutions)
            mechanism_map = {}
            for s in log_solutions:
                try:
                    obj_int = int(round(s.get('objective', 0)))
                except Exception:
                    continue
                mech = s.get('mechanism')
                if mech:
                    mechanism_map[obj_int] = mech
            results['solution_mechanisms'] = mechanism_map

            # Parse reproducibility metadata and augment results
            meta = self.parse_gurobi_metadata(log_file)
            results.update({
                'gurobi_version': meta.get('gurobi_version'),
                'cpu_model': meta.get('cpu_model'),
                'root_relax_obj': meta.get('root_relax_obj'),
                'presolve_rows_removed': meta.get('presolve_rows_removed'),
                'presolve_cols_removed': meta.get('presolve_cols_removed'),
                'cuts': meta.get('cuts', {})
            })

            # # Print comparison
            # print(f" Solution Count Comparison:")
            # print(f"   Callbacks recorded: {len(self.solutions_found)} unique solutions")
            # print(f"   Log file shows: {len(log_solutions)} solutions")
            # print(f"   Callback calls: {self.callback_count}")
            # print(f"   Duplicate solutions filtered: {self.duplicate_count}")

            if debug:
                # print(f"\n🔍 Detailed comparison:")
                # Extract calculated objectives from solutions (index 2)
                callback_objectives = [s[2] if len(s) > 2 else 'N/A' for s in self.solutions_found]
                log_objectives_int = [int(round(s['objective'])) for s in log_solutions]
                # print(f"   Callback objectives: {callback_objectives}")
                # print(f"   Log objectives: {log_objectives_int}")

                # Always write a detailed debug file with the last session only
                debug_file = log_file.replace('.log', '_debug.txt')
                with open(debug_file, 'w') as f:
                    f.write("=== CALLBACK SOLUTIONS ===\n")
                    for i, sol in enumerate(self.solutions_found):
                        if len(sol) >= 6:
                            time_val, gurobi_obj, calc_obj, gap, nodes, phase = sol[:6]
                            gap_str = f"{gap:.4f}%" if gap is not None else "N/A"
                            f.write(f"{i+1}: time={time_val:.6f}, calc_obj={calc_obj}, gurobi_obj={gurobi_obj:.1f}, gap={gap_str}, nodes={nodes}, phase={phase}\n")
                        elif len(sol) >= 5:
                            time_val, gurobi_obj, calc_obj, gap, nodes = sol[:5]
                            gap_str = f"{gap:.4f}%" if gap is not None else "N/A"
                            f.write(f"{i+1}: time={time_val:.6f}, calc_obj={calc_obj}, gurobi_obj={gurobi_obj:.1f}, gap={gap_str}, nodes={nodes}\n")
                        else:
                            f.write(f"{i+1}: {sol}\n")

                    f.write("\n=== LOG SOLUTIONS FOUND ===\n")
                    for i, sol in enumerate(log_solutions):
                        f.write(f"{i+1}: {sol}\n")

                    # Read and restrict to last session
                    with open(log_file, 'r') as log:
                        content_all = log.read()
                    content = _extract_last_gurobi_session(content_all)
                    lines = content.split('\n')

                    # Mark lines that likely contain solution info (heuristics / incumbents / summaries)
                    f.write("\n=== LINES WITH POTENTIAL SOLUTIONS (LAST SESSION) ===\n")
                    for i, line in enumerate(lines):
                        tag = ""
                        obj_hit = None

                        # Heuristic lines
                        m_heur = re.search(r'Found heuristic solution: objective\s+([\d\.\-]+)', line)
                        if m_heur:
                            tag = "HEUR"
                            try:
                                obj_hit = int(round(float(m_heur.group(1))))
                            except Exception:
                                obj_hit = None

                        # Incumbent lines (H or *)
                        if not tag and re.match(r'^\s*[H\*]\s+\d+\s+\d+', line):
                            tag = "INC"
                            # Try to pull the incumbent value printed near the end of the line
                            m_obj = re.search(r'([0-9]{4,}\.0+)', line)
                            if m_obj:
                                try:
                                    obj_hit = int(round(float(m_obj.group(1))))
                                except Exception:
                                    obj_hit = None

                        # Summary markers
                        if not tag and ('Best objective' in line or 'Optimal solution found' in line):
                            tag = "SUMMARY"

                        if tag:
                            match_flag = ""
                            if obj_hit is not None and isinstance(callback_objectives[0] if callback_objectives else None, (int, float)):
                                match_flag = "MATCH" if obj_hit in set(int(v) for v in callback_objectives if isinstance(v, (int,float))) else "—"
                            f.write(f"Line {i+1:4d} [{tag:7s}] {line}")
                            if obj_hit is not None:
                                f.write(f"    -> obj={obj_hit} {match_flag}\n")
                            else:
                                f.write("\n")

                    # Save last session log (optionally capped)
                    if debug_log_max_lines is not None:
                        f.write(f"\n=== FIRST {debug_log_max_lines} LINES OF LOG (LAST SESSION) ===\n")
                        lines_to_write = lines[:debug_log_max_lines]
                    else:
                        f.write("\n=== FULL LOG (LAST SESSION) ===\n")
                        lines_to_write = lines

                    for i, line in enumerate(lines_to_write):
                        f.write(f"{i+1}: {line}\n")

                # print(f"   Debug info saved to: {debug_file}")
                # if len(self.solutions_found) != len(log_solutions):
                #     print(f"\n   💡 Counts differ; check {debug_file} for line-by-line matches and patterns.")
                # else:
                #     print(f"\n   ✅ Counts match; see {debug_file} for detailed line-by-line matches.")

                # Identify any callback solutions not present in parsed log (by integer objective)
                log_objectives_set = set(log_objectives_int)
                missing_from_log = []
                for sol in self.solutions_found:
                    calc_obj = sol[2] if len(sol) > 2 else None
                    if isinstance(calc_obj, (int, float)) and int(calc_obj) not in log_objectives_set:
                        missing_from_log.append(int(calc_obj))
                # if missing_from_log:
                #     print(f"\n   Solutions found by callback but not in parsed log: {missing_from_log}")
                #     print(f"      This means Gurobi is using a log format.")

        return results

    def format_results_text(self, results) -> str:
        buf = io.StringIO()
        buf.write("\n" + "="*80 + "\n")
        buf.write("📈 SOLUTION DISCOVERY ANALYSIS\n")
        buf.write("="*80 + "\n")

        status_str = "OPTIMAL" if results['status'] == GRB.Status.OPTIMAL else "TIME_LIMIT"
        buf.write(f"Status: {status_str}\n")
        buf.write(f"Runtime: {results['runtime']:.3f}s (Gurobi internal measurement)\n")
        buf.write(f"Wall time: {results['wall_time']:.3f}s (external Python timer)\n")
        buf.write("⏱️  Runtime vs Wall time:\n")
        buf.write("   - Runtime: Time reported by Gurobi (solver computation only)\n")
        buf.write("   - Wall time: Total elapsed time including Python overhead\n")
        buf.write(f"Final objective: {results['calc_objective']} (Gurobi: {results['gurobi_objective']})\n")
        if results.get('gap') is not None:
            buf.write(f"Final gap: {results['gap']:.6f}%\n")
        else:
            buf.write("Final gap: N/A\n")
        buf.write(f"Nodes explored: {results.get('node_count', 'N/A')}\n")
        buf.write(f"Threads used: {results.get('threads', 'N/A')}\n")
        if results.get('work_units_total') is not None:
            buf.write(f"Deterministic work units (total): {results['work_units_total']}\n")
        if results.get('sec_per_work_unit') is not None:
            buf.write(f"Seconds per work unit: {results['sec_per_work_unit']:.6f} s/WU\n")
        if results.get('gurobi_version'):
            buf.write(f"Gurobi version: {results['gurobi_version']}\n")
        if results.get('cpu_model'):
            buf.write(f"CPU: {results['cpu_model']}\n")
        if results.get('params'):
            p = results['params']
            buf.write(
                "Params: "
                f"Heuristics={p.get('Heuristics','')}, "
                f"MIPFocus={p.get('MIPFocus','')}, "
                f"TimeLimit={p.get('TimeLimit','')}, "
                f"Cuts={p.get('Cuts','')}, "
                f"Presolve={p.get('Presolve','')}, "
                f"PresolvePasses={p.get('PresolvePasses','')}, "
                f"Symmetry={p.get('Symmetry','')}, "
                f"VarBranch={p.get('VarBranch','')}, "
                f"NodefileStart={p.get('NodefileStart','')}\n"
            )
        if results.get('root_relax_obj') is not None:
            buf.write(f"Root relaxation objective: {results['root_relax_obj']}\n")
        if results.get('presolve_rows_removed') is not None:
            buf.write(f"Presolve removed: rows={results['presolve_rows_removed']}, cols={results['presolve_cols_removed']}\n")
        if results.get('cuts'):
            try:
                total_cuts = sum(results['cuts'].values()) if isinstance(results['cuts'], dict) else None
                buf.write(f"Cuts total: {total_cuts} | detail: {results['cuts']}\n")
            except Exception:
                buf.write(f"Cuts (root/summary): {results['cuts']}\n")

        buf.write("\n📊 Solution Statistics:\n")
        buf.write(f"   Unique solutions found: {results.get('unique_solutions', len(results['solutions']))}\n")
        buf.write(f"   Total callbacks: {results.get('callback_count', 'N/A')}\n")
        buf.write(f"   Duplicate solutions: {results.get('duplicate_solutions', 'N/A')}\n")

        if results.get('optimal_found_at') is not None:
            buf.write("\n🎯 Optimal Discovery:\n")
            buf.write(f"   Found at: {results['optimal_found_at']:.3f}s\n")
            if results.get('optimal_gap_when_found') is not None:
                buf.write(f"   Gap when found: {results['optimal_gap_when_found']:.4f}%\n")
            if results.get('optimal_phase'):
                buf.write(f"   Found in phase: {results['optimal_phase']}\n")
            buf.write(f"   Proof time: {results.get('proof_time', 0):.3f}s ({results.get('proof_percentage', 0):.1f}% of runtime)\n")
            buf.write(f"   Discovery rank: {results.get('optimal_discovery_rank')} of {results.get('total_solutions_found')}\n")
            buf.write(f"   Solutions after optimal: {results.get('solutions_after_optimal')}\n")

        buf.write("\n📋 Solution Timeline:\n")
        buf.write(f"{'#':>3} {'Time (s)':>10} {'Calc Obj':>12} {'Gurobi Obj':>12} {'Gap (%)':>10} {'Nodes':>8} {'Phase':>15} {'Mechanism':>11}\n")
        buf.write("-" * 75 + "\n")

        mech_map = results.get('solution_mechanisms', {})

        for i, sol in enumerate(results['solutions']):  # Show first 10
            if len(sol) >= 6:
                time_val, gurobi_obj, calc_obj, gap, nodes, phase = sol[:6]
            elif len(sol) >= 5:
                time_val, gurobi_obj, calc_obj, gap, nodes = sol[:5]
                phase = 'root' if nodes == 0 else 'branch-and-bound'
            else:
                time_val, gurobi_obj, calc_obj, gap = sol[:4]
                nodes = 0
                phase = 'unknown'
            gap_str = f"{gap:.4f}" if gap is not None else "N/A"
            nodes = int(nodes) if nodes is not None else 0
            mech = mech_map.get(int(calc_obj))
            if not mech:
                mech = 'root' if nodes == 0 else 'node'
            buf.write(f"{i+1:3d} {time_val:10.6f} {int(calc_obj):12d} {gurobi_obj:12.1f} {gap_str:>10} {nodes:8d} {phase:>15} {mech:>11}\n")

        # if len(results['solutions']) > 10:
        #     buf.write(f"... and {len(results['solutions']) - 10} more solutions\n")

        return buf.getvalue()

    def print_results(self, results, to_file_path: Optional[str] = None):
        """Write a nicely formatted report to a file (no console output)."""
        text = self.format_results_text(results)
        # print(text)                       # ← disabled
        if to_file_path:
            try:
                os.makedirs(os.path.dirname(to_file_path), exist_ok=True)
                with open(to_file_path, "w", encoding="utf-8") as f:
                    f.write(text)
            except Exception as e:
                # print(f"⚠️ Failed to write report to {to_file_path}: {e}")  # ← disabled
                pass

    def save_results_to_csv(self, results, filename='solution_discovery.csv'):
        """Save detailed results to CSV"""
        with open(filename, 'w', newline='') as f:
            writer = csv.writer(f)

            # Write summary
            writer.writerow(['=== SUMMARY ==='])
            writer.writerow(['Status', 'OPTIMAL' if results['status'] == GRB.Status.OPTIMAL else 'TIME_LIMIT'])
            writer.writerow(['Threads', results.get('threads', 0)])
            writer.writerow(['Nodes Explored', results.get('node_count', 0)])
            writer.writerow(['Simplex Iterations', results.get('simplex_iterations', 0)])
            writer.writerow(['Gurobi Final Objective', results['gurobi_objective']])
            writer.writerow(['Calculated Final Objective', results['calc_objective']])
            writer.writerow(['Final Gap (%)', results['gap'] if results['gap'] is not None else ''])
            writer.writerow(['Runtime', results['runtime']])
            writer.writerow(['Wall Time', results['wall_time']])
            writer.writerow(['Time Difference Note', 'Runtime = Gurobi solver time only; Wall Time = Total elapsed time including Python overhead'])
            writer.writerow(['Callback Calls', results.get('callback_count', 'N/A')])
            writer.writerow(['Duplicate Solutions', results.get('duplicate_solutions', 'N/A')])
            writer.writerow(['Unique Solutions', results.get('unique_solutions', len(results['solutions']))])
            writer.writerow(['Deterministic Work Units (Total)', results.get('work_units_total', '')])
            sec_per_wu = results.get('sec_per_work_unit')
            writer.writerow(['Seconds per Work Unit', f"{sec_per_wu:.6f}" if sec_per_wu is not None else ''])

            # Key parameters for experiment reproducibility / tuning
            writer.writerow(['=== KEY PARAMETERS ==='])
            p = results.get('params', {})
            def _p(name):
                return '' if p.get(name) is None else p.get(name)
            # Minimal must-haves
            writer.writerow(['Heuristics', _p('Heuristics')])
            writer.writerow(['MIPFocus', _p('MIPFocus')])
            writer.writerow(['TimeLimit', _p('TimeLimit')])
            # Common knobs you may tweak later
            writer.writerow(['Cuts', _p('Cuts')])
            writer.writerow(['CutPasses', _p('CutPasses')])
            writer.writerow(['Presolve', _p('Presolve')])
            writer.writerow(['PresolvePasses', _p('PresolvePasses')])
            writer.writerow(['Symmetry', _p('Symmetry')])
            writer.writerow(['VarBranch', _p('VarBranch')])
            writer.writerow(['NodefileStart', _p('NodefileStart')])
            writer.writerow(['Method', _p('Method')])
            # Already captured elsewhere but listed here for completeness
            writer.writerow(['Threads (param)', _p('Threads')])
            writer.writerow(['Seed (param)', _p('Seed')])

            # Reproducibility metadata
            writer.writerow(['Gurobi Version', results.get('gurobi_version', '')])
            writer.writerow(['CPU Model', results.get('cpu_model', '')])
            writer.writerow(['Seed', results.get('seed', '')])
            writer.writerow(['Model Vars', results.get('nvars', '')])
            writer.writerow(['Model Constrs', results.get('nconstrs', '')])
            if results.get('root_relax_obj') is not None:
                writer.writerow(['Root Relaxation Objective', results['root_relax_obj']])
            if results.get('presolve_rows_removed') is not None:
                writer.writerow(['Presolve Rows Removed', results['presolve_rows_removed']])
                writer.writerow(['Presolve Cols Removed', results['presolve_cols_removed']])

            writer.writerow([])
            writer.writerow(['=== PROOF PHASE ANALYSIS ==='])
            writer.writerow(['Optimal Found At', results['optimal_found_at'] if results['optimal_found_at'] is not None else ''])
            if results.get('optimal_gap_when_found') is not None:
                writer.writerow(['Gap When Optimal Found (%)', f"{results['optimal_gap_when_found']:.4f}"])
            if results.get('optimal_phase'):
                writer.writerow(['Phase When Found', results['optimal_phase']])

            if results['optimal_found_at'] is not None:
                writer.writerow(['Proof Time', results.get('proof_time', 0)])
                writer.writerow(['Proof Percentage', results.get('proof_percentage', 0)])
                writer.writerow(['Optimal Discovery Rank', results.get('optimal_discovery_rank', '')])
                writer.writerow(['Total Solutions Found', results.get('total_solutions_found', '')])
                writer.writerow(['Solutions After Optimal', results.get('solutions_after_optimal', '')])
                writer.writerow(['Optimal Found % of Runtime', f"{results.get('optimal_found_percentage', 0):.2f}"])
                writer.writerow(['Optimal Found Early', 'Yes' if results.get('optimal_found_early', False) else 'No'])

            writer.writerow([])
            writer.writerow(['=== SOLUTION DISCOVERY TIMELINE ==='])
            writer.writerow(['Time (s)', 'Gurobi Obj', 'Calculated Obj', 'Gap (%)', 'Nodes', 'Phase', 'Mechanism'])

            mech_map = results.get('solution_mechanisms', {})
            for solution in results['solutions']:
                if len(solution) == 6:
                    sol_time, gurobi_obj, calc_obj, sol_gap, nodes, phase = solution
                elif len(solution) >= 5:
                    sol_time, gurobi_obj, calc_obj, sol_gap, nodes = solution[:5]
                    phase = 'root' if nodes == 0 else 'branch-and-bound'
                else:
                    sol_time, gurobi_obj, calc_obj, sol_gap = solution[:4]
                    nodes = 0
                    phase = 'unknown'
                # Ensure nodes is an integer
                nodes = int(nodes) if nodes is not None else 0
                gap_value = f"{sol_gap:.4f}" if sol_gap is not None else ''
                mech = mech_map.get(int(calc_obj))
                if not mech:
                    mech = 'root' if nodes == 0 else 'node'
                writer.writerow([f"{sol_time:.6f}", f"{gurobi_obj:.1f}", int(calc_obj), gap_value, nodes, phase, mech])

            # Optional progress samples
            if results.get('progress_samples'):
                writer.writerow([])
                writer.writerow(['=== PROGRESS SAMPLES (1-s interval) ==='])
                writer.writerow(['Time (s)', 'Type', 'Incumbent', 'Best Bound', 'Gap (%)', 'Nodes', 'Work Units'])
                for s in results['progress_samples']:
                    gapv = '' if s.get('gap') is None else f"{s['gap']:.4f}"
                    writer.writerow([
                        f"{s['time']:.3f}",
                        s.get('type', 'sample'),
                        s.get('best',''),
                        s.get('bound',''),
                        gapv,
                        s.get('nodes',''),
                        '' if s.get('work') is None else f"{s['work']:.6f}"
                    ])


    def get_optimal_discovery_summary(self, results):
        """Get a summary of when the optimal solution was discovered"""
        if results['optimal_found_at'] is None:
            return {
                'optimal_found': False,
                'message': 'No optimal solution found'
            }

        summary = {
            'optimal_found': True,
            'discovery_time': results['optimal_found_at'],
            'total_runtime': results['runtime'],
            'discovery_percentage': results.get('optimal_found_percentage', 0),
            'proof_time': results.get('proof_time', 0),
            'proof_percentage': results.get('proof_percentage', 0),
            'discovery_rank': results.get('optimal_discovery_rank', 'Unknown'),
            'total_solutions': results.get('total_solutions_found', 'Unknown'),
            'solutions_after': results.get('solutions_after_optimal', 'Unknown'),
            'found_early': results.get('optimal_found_early', False)
        }

        # Create a human-readable message
        if summary['discovery_percentage'] < 10:
            timing = "very early"
        elif summary['discovery_percentage'] < 25:
            timing = "early"
        elif summary['discovery_percentage'] < 50:
            timing = "midway"
        elif summary['discovery_percentage'] < 75:
            timing = "late"
        else:
            timing = "very late"

        summary['message'] = f"Optimal found {timing} ({summary['discovery_percentage']:.1f}% of runtime) at rank {summary['discovery_rank']}"

        return summary


# Example usage
if __name__ == "__main__":
    import os
    import sys

    # ---- CLI: instance file (positional #1) and seed (positional #2) ----
    # ---- CLI: instance file (positional #1), seed (positional #2),
    #           heuristics (positional #3, optional), mipfocus (positional #4, optional) ----
    DEFAULT_INSTANCE = "instances/U15"
    DEFAULT_SEED = 0
    DEFAULT_HEURISTICS = 0 # keep Gurobi default when None
    DEFAULT_MIPFOCUS = None  # keep Gurobi default when None

    # Instance path
    if len(sys.argv) > 1:
        instance_file = sys.argv[1]
    else:
        instance_file = DEFAULT_INSTANCE

    # Seed (optional second argument)
    if len(sys.argv) > 2:
        try:
            seed = int(sys.argv[2])
        except ValueError:
            seed = DEFAULT_SEED
    else:
        seed = DEFAULT_SEED

    # Heuristics (optional third argument: float in [0,1])
    if len(sys.argv) > 3:
        try:
            heuristics = float(sys.argv[3])
            if not (0.0 <= heuristics <= 1.0):
                # out of range: ignore and keep default
                heuristics = DEFAULT_HEURISTICS
        except ValueError:
            heuristics = DEFAULT_HEURISTICS
    else:
        heuristics = DEFAULT_HEURISTICS

    # MIPFocus (optional fourth argument: int in {0,1,2,3})
    if len(sys.argv) > 4:
        try:
            mipfocus = int(sys.argv[4])
            if mipfocus not in (0, 1, 2, 3):
                mipfocus = DEFAULT_MIPFOCUS
        except ValueError:
            mipfocus = DEFAULT_MIPFOCUS
    else:
        mipfocus = DEFAULT_MIPFOCUS

    # Extract just the instance name for output file
    instance_name = os.path.basename(instance_file).replace('.txt', '')

    # Create output directories if they don't exist
    os.makedirs("results/callback", exist_ok=True)
    os.makedirs("results/callback/logs", exist_ok=True)

    # Build a suffix for files so different params don't overwrite each other
    suffix = f"Seed_{seed}"
    if heuristics is not None:
        suffix += f"__H_{heuristics:g}"
    if mipfocus is not None:
        suffix += f"__MF_{mipfocus}"

    # Load instance
    tkp = TemporalKP()
    tkp.loadTKP(instance_file)

    # Solve with precise tracking
    log_file = f"results/callback/logs/{instance_name}__{suffix}.log"
    results = tkp.solve_with_tracking(
        time_limit=1800,
        verbose=False,
        use_callbacks=True,
        debug=True,  # Enable debug mode
        log_file=log_file,
        save_log=True,
        seed=seed,
        threads=1,  # keep Gurobi's default thread choice
        sample_progress=True,  # collect snapshots across the whole run (no cutoff)
        progress_sample_interval=1.0,
        progress_max_time=None,
        debug_log_max_lines=None,
        # NEW: thread through optional tuning params (your solver will set them if not None)
        heuristics=heuristics,
        mipfocus=mipfocus,
    )

    # Print results
    report_path = f"results/callback/logs/{instance_name}__{suffix}_report.txt"
    tkp.print_results(results, to_file_path=report_path)

    # Save to CSV in results folder
    filename = f"results/callback/{instance_name}__{suffix}_.csv"
    tkp.save_results_to_csv(results, filename=filename)