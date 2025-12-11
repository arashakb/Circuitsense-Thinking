import os
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Add parent directories to path for utils import
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../..'))
print(sys.path)
import json
import numpy as np
import random

from concurrent.futures import ThreadPoolExecutor
import threading

import argparse
from tqdm import tqdm

from grid_rules import gen_circuit, Circuit, TYPE_RESISTOR, TYPE_CAPACITOR, TYPE_INDUCTOR, TYPE_VOLTAGE_SOURCE, TYPE_CURRENT_SOURCE, TYPE_VCCS, TYPE_VCVS, TYPE_CCCS, TYPE_CCVS, TYPE_SHORT, MEAS_TYPE_VOLTAGE, MEAS_TYPE_CURRENT, TYPE_OPAMP_INVERTING, TYPE_OPAMP_NONINVERTING, TYPE_OPAMP_BUFFER, TYPE_OPAMP_INTEGRATOR, TYPE_OPAMP_DIFFERENTIATOR, TYPE_OPAMP_SUMMING, MEAS_TYPE_NONE, UNIT_MODE_1

# Import topology classifier for filtering
try:
    from utils.circuit_classifier import classify_rlc_topology, get_difficulty_level
    TOPOLOGY_CLASSIFIER_AVAILABLE = True
except ImportError:
    print("Warning: Topology classifier not available. Topology filtering will be disabled.")
    TOPOLOGY_CLASSIFIER_AVAILABLE = False

# Global file lock for thread-safe writing
file_write_lock = threading.Lock()


def gen_series_circuit(note="v11", id="", num_components=3, symbolic=False, rlc=False, no_meas=False):
    """Generate a series RLC circuit (linear chain).
    
    Creates a circuit with components in series: V1 -- R1 -- C1 -- L1 -- GND
    
    Args:
        note: Circuit note version
        id: Circuit identifier
        num_components: Number of RLC components (excluding voltage source)
        symbolic: Use symbolic component names
        rlc: RLC mode (enforces reactive components)
        no_meas: Hide measurements
        
    Returns:
        Circuit object or None if generation fails
    """
    if int(note[1:]) != 11:
        raise NotImplementedError("Only v11 generation supported")
    
    # Series circuit: linear chain
    # Grid: m=2 rows, n=num_components+1 columns
    # Top row: series components
    # Bottom row: ground (node 0), connected via one vertical edge
    m = 2
    n = num_components + 1
    
    # Component value ranges
    comp_mean_value = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 10]
    comp_max_value = [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 50, 50, 1, 10, 10, 50, 100]
    
    # Initialize grid arrays
    # For series circuit: top row has components in series
    # Vertical edges connect first and last top nodes to ground (ensures degree >= 2)
    # Bottom row has shorts to connect bottom nodes (ensures degree >= 2)
    has_vedge = np.zeros((m-1, n), dtype=int)  # Initialize vertical edges
    has_vedge[0, 0] = 1  # Connect first top node to ground
    has_vedge[0, n-1] = 1  # Connect last top node to ground
    has_hedge = np.zeros((m, n-1), dtype=int)  # Initialize horizontal edges
    has_hedge[0, :] = 1  # Top row has horizontal edges (series chain)
    has_hedge[1, :] = 1  # Bottom row has shorts (connects all bottom nodes to ground)
    
    vcomp_type = np.zeros((m-1, n), dtype=int)
    vcomp_type[0, 0] = TYPE_SHORT  # First vertical edge is a short (ground)
    vcomp_type[0, n-1] = TYPE_SHORT  # Last vertical edge is a short (ground)
    hcomp_type = np.zeros((m, n-1), dtype=int)
    vcomp_label = np.ones((m-1, n), dtype=int)
    hcomp_label = np.ones((m, n-1), dtype=int)
    vcomp_value = np.zeros((m-1, n), dtype=int)
    hcomp_value = np.zeros((m, n-1), dtype=int)
    vcomp_value_unit = np.zeros((m-1, n), dtype=int)
    hcomp_value_unit = np.zeros((m, n-1), dtype=int)
    vcomp_measure = np.zeros((m-1, n), dtype=int)
    hcomp_measure = np.zeros((m, n-1), dtype=int)
    vcomp_measure_label = np.full((m-1, n), -1, dtype=int)
    hcomp_measure_label = np.full((m, n-1), -1, dtype=int)
    vcomp_direction = np.zeros((m-1, n), dtype=int)
    hcomp_direction = np.zeros((m, n-1), dtype=int)
    vcomp_measure_direction = np.zeros((m-1, n), dtype=int)
    hcomp_measure_direction = np.zeros((m, n-1), dtype=int)
    vcomp_control_meas_label = np.full((m-1, n), -1, dtype=int)  # -1 means no control
    hcomp_control_meas_label = np.full((m, n-1), -1, dtype=int)  # -1 means no control
    
    # Component types for RLC: R, C, L
    rlc_types = [TYPE_RESISTOR, TYPE_CAPACITOR, TYPE_INDUCTOR]
    
    # First component: voltage source
    hcomp_type[0][0] = TYPE_VOLTAGE_SOURCE
    hcomp_value[0][0] = np.random.randint(1, 10) if not symbolic else 1
    hcomp_value_unit[0][0] = UNIT_MODE_1
    hcomp_label[0][0] = 1
    
    # Remaining components: RLC components
    component_labels = [1]  # Track used labels
    reactive_count = 0
    
    for i in range(1, n-1):
        # Choose component type
        if rlc and reactive_count == 0:
            # Ensure at least one reactive component
            comp_type = random.choice([TYPE_CAPACITOR, TYPE_INDUCTOR])
            reactive_count += 1
        elif rlc and i == n-2 and reactive_count == 0:
            # Last component must be reactive if none yet
            comp_type = random.choice([TYPE_CAPACITOR, TYPE_INDUCTOR])
            reactive_count += 1
        else:
            comp_type = random.choice(rlc_types)
            if comp_type in [TYPE_CAPACITOR, TYPE_INDUCTOR]:
                reactive_count += 1
        
        hcomp_type[0][i] = comp_type
        hcomp_value[0][i] = np.random.randint(comp_mean_value[comp_type], comp_max_value[comp_type]) if not symbolic else 1
        hcomp_value_unit[0][i] = UNIT_MODE_1
        
        # Assign unique label
        label = max(component_labels) + 1
        component_labels.append(label)
        hcomp_label[0][i] = label
    
    # Bottom row: shorts connecting all bottom nodes (ground connections, ensures degree >= 2)
    for i in range(n-1):
        hcomp_type[1][i] = TYPE_SHORT
        hcomp_label[1][i] = 1  # All shorts can share label
    
    # Spacing
    vertical_dis = np.array([0.0, 4.0])
    horizontal_dis = np.arange(n) * 3.0
    
    # Create circuit
    try:
        circ = Circuit(
            m=m, n=n,
            vertical_dis=vertical_dis,
            horizontal_dis=horizontal_dis,
            has_vedge=has_vedge,
            has_hedge=has_hedge,
            vcomp_type=vcomp_type,
            hcomp_type=hcomp_type,
            vcomp_label=vcomp_label,
            hcomp_label=hcomp_label,
            vcomp_value=vcomp_value,
            hcomp_value=hcomp_value,
            vcomp_value_unit=vcomp_value_unit,
            hcomp_value_unit=hcomp_value_unit,
            vcomp_measure=vcomp_measure,
            hcomp_measure=hcomp_measure,
            vcomp_measure_label=vcomp_measure_label,
            hcomp_measure_label=hcomp_measure_label,
            vcomp_direction=vcomp_direction,
            hcomp_direction=hcomp_direction,
            vcomp_measure_direction=vcomp_measure_direction,
            hcomp_measure_direction=hcomp_measure_direction,
            vcomp_control_meas_label=vcomp_control_meas_label,
            hcomp_control_meas_label=hcomp_control_meas_label,
            use_value_annotation=not symbolic,
            note=note,
            id=id,
            label_numerical_subscript=True,
            rlc=rlc,
            no_meas=no_meas
        )
        return circ
    except Exception as e:
        return None


def gen_parallel_circuit(note="v11", id="", num_components=3, symbolic=False, rlc=False, no_meas=False):
    """Generate a parallel RLC circuit.
    
    Creates a circuit with components in parallel: All components connect between two nodes.
    Uses a grid structure where multiple vertical edges connect the same two rows.
    
    Args:
        note: Circuit note version
        id: Circuit identifier
        num_components: Number of RLC components (excluding voltage source)
        symbolic: Use symbolic component names
        rlc: RLC mode (enforces reactive components)
        no_meas: Hide measurements
        
    Returns:
        Circuit object or None if generation fails
    """
    if int(note[1:]) != 11:
        raise NotImplementedError("Only v11 generation supported")
    
    # Parallel circuit: all components between two nodes
    # Grid: m=2 rows, n=num_components+1 columns
    # All components are vertical edges connecting the two rows
    # Horizontal edges connect columns to form the two nodes
    m = 2
    n = num_components + 1
    
    # Component value ranges
    comp_mean_value = [1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 10]
    comp_max_value = [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 50, 50, 1, 10, 10, 50, 100]
    
    # Initialize grid arrays
    has_vedge = np.ones((m-1, n), dtype=int)   # Vertical edges between the two rows
    has_hedge = np.ones((m, n-1), dtype=int)  # Horizontal edges to connect columns (form nodes)
    
    vcomp_type = np.zeros((m-1, n), dtype=int)
    hcomp_type = np.zeros((m, n-1), dtype=int)
    vcomp_label = np.ones((m-1, n), dtype=int)
    hcomp_label = np.ones((m, n-1), dtype=int)
    vcomp_value = np.zeros((m-1, n), dtype=int)
    hcomp_value = np.zeros((m, n-1), dtype=int)
    vcomp_value_unit = np.zeros((m-1, n), dtype=int)
    hcomp_value_unit = np.zeros((m, n-1), dtype=int)
    vcomp_measure = np.zeros((m-1, n), dtype=int)
    hcomp_measure = np.zeros((m, n-1), dtype=int)
    vcomp_measure_label = np.full((m-1, n), -1, dtype=int)
    hcomp_measure_label = np.full((m, n-1), -1, dtype=int)
    vcomp_direction = np.zeros((m-1, n), dtype=int)
    hcomp_direction = np.zeros((m, n-1), dtype=int)
    vcomp_measure_direction = np.zeros((m-1, n), dtype=int)
    hcomp_measure_direction = np.zeros((m, n-1), dtype=int)
    vcomp_control_meas_label = np.full((m-1, n), -1, dtype=int)  # -1 means no control
    hcomp_control_meas_label = np.full((m, n-1), -1, dtype=int)  # -1 means no control
    
    # Component types for RLC: R, C, L
    rlc_types = [TYPE_RESISTOR, TYPE_CAPACITOR, TYPE_INDUCTOR]
    
    # Horizontal edges are shorts (to connect columns and form two nodes)
    hcomp_type[:, :] = TYPE_SHORT
    
    # First vertical component: voltage source
    vcomp_type[0][0] = TYPE_VOLTAGE_SOURCE
    vcomp_value[0][0] = np.random.randint(1, 10) if not symbolic else 1
    vcomp_value_unit[0][0] = UNIT_MODE_1
    vcomp_label[0][0] = 1
    
    # Remaining components: RLC components in parallel
    component_labels = [1]
    reactive_count = 0
    
    for j in range(1, n):
        # Choose component type
        if rlc and reactive_count == 0:
            comp_type = random.choice([TYPE_CAPACITOR, TYPE_INDUCTOR])
            reactive_count += 1
        elif rlc and j == n-1 and reactive_count == 0:
            # Last component must be reactive if none yet
            comp_type = random.choice([TYPE_CAPACITOR, TYPE_INDUCTOR])
            reactive_count += 1
        else:
            comp_type = random.choice(rlc_types)
            if comp_type in [TYPE_CAPACITOR, TYPE_INDUCTOR]:
                reactive_count += 1
        
        vcomp_type[0][j] = comp_type
        vcomp_value[0][j] = np.random.randint(comp_mean_value[comp_type], comp_max_value[comp_type]) if not symbolic else 1
        vcomp_value_unit[0][j] = UNIT_MODE_1
        
        label = max(component_labels) + 1
        component_labels.append(label)
        vcomp_label[0][j] = label
    
    # Spacing
    vertical_dis = np.array([0.0, 4.0])
    horizontal_dis = np.arange(n) * 3.0
    
    # Create circuit
    try:
        circ = Circuit(
            m=m, n=n,
            vertical_dis=vertical_dis,
            horizontal_dis=horizontal_dis,
            has_vedge=has_vedge,
            has_hedge=has_hedge,
            vcomp_type=vcomp_type,
            hcomp_type=hcomp_type,
            vcomp_label=vcomp_label,
            hcomp_label=hcomp_label,
            vcomp_value=vcomp_value,
            hcomp_value=hcomp_value,
            vcomp_value_unit=vcomp_value_unit,
            hcomp_value_unit=hcomp_value_unit,
            vcomp_measure=vcomp_measure,
            hcomp_measure=hcomp_measure,
            vcomp_measure_label=vcomp_measure_label,
            hcomp_measure_label=hcomp_measure_label,
            vcomp_direction=vcomp_direction,
            hcomp_direction=hcomp_direction,
            vcomp_measure_direction=vcomp_measure_direction,
            hcomp_measure_direction=hcomp_measure_direction,
            vcomp_control_meas_label=vcomp_control_meas_label,
            hcomp_control_meas_label=hcomp_control_meas_label,
            use_value_annotation=not symbolic,
            note=note,
            id=id,
            label_numerical_subscript=True,
            rlc=rlc,
            no_meas=no_meas
        )
        return circ
    except Exception as e:
        return None

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--note", type=str, default="v11")
    parser.add_argument("--gen_num", type=int, default=1000)
    parser.add_argument("--save_path", type=str, default="./data/grid/test.json")
    parser.add_argument("--num_proc", type=int, default=8)
    parser.add_argument("--symbolic", action="store_true", help="Generate symbolic circuits (component names instead of values)")
    parser.add_argument("--simple_circuits", action="store_true", help="Generate simpler circuits for faster equation analysis")
    parser.add_argument("--integrator", action="store_true", help="Guarantee exactly one integrator op-amp in each generated circuit")
    parser.add_argument("--rlc", action="store_true", help="Generate RLC networks: enforce one AC V source (negative at node 0) and at least one reactive component")
    parser.add_argument("--no-meas", dest="no_meas", action="store_true", help="Hide all probe drawings except those required to control dependent sources")
    parser.add_argument("--topology", type=str, choices=['series', 'parallel', 'mesh', None],
                       default=None,
                       help="Filter generation to specific topology (series=easy, parallel=medium, mesh=hard). Will generate until desired count is reached.")
    parser.add_argument("--difficulty", type=str, choices=['easy', 'medium', 'hard', None],
                       default=None,
                       help="Filter generation to specific difficulty level (easy=series, medium=parallel, hard=mesh). Overrides --topology if both specified.")
    parser.add_argument("--num_components", type=int, default=None,
                       help="Number of RLC components (excluding voltage source) for series/parallel circuits. Default: random 2-5 for series, 2-4 for parallel")

    args = parser.parse_args()
    
    # Map difficulty to topology if specified
    if args.difficulty:
        difficulty_to_topology = {
            'easy': 'series',
            'medium': 'parallel',
            'hard': 'mesh'
        }
        args.topology = difficulty_to_topology[args.difficulty]
        print(f"Difficulty '{args.difficulty}' mapped to topology '{args.topology}'")
    
    return args

def threading_task(task_id, seed, note, gen_num, save_path, symbolic=False, simple_circuits=False, integrator=False, rlc=False, no_meas=False, topology_filter=None, num_components=None, max_attempts_per_circuit=200):
    """Generate circuits with optional topology filtering.
    
    Args:
        task_id: Task identifier
        seed: Random seed
        note: Circuit note version
        gen_num: Number of circuits to generate (will keep generating until this many match topology_filter)
        save_path: Path to save circuits
        symbolic: Generate symbolic circuits
        simple_circuits: Generate simpler circuits
        integrator: Guarantee integrator op-amp
        rlc: RLC-only mode
        no_meas: Hide measurements
        topology_filter: 'series', 'parallel', 'mesh', or None (no filter)
        num_components: Number of RLC components (excluding voltage source) for series/parallel. Default: random
        max_attempts_per_circuit: Maximum attempts per circuit before giving up
    """
    np.random.seed(seed)
    random.seed(seed)
    cnt = 0
    total_attempts = 0
    skipped_count = 0
    
    if topology_filter and TOPOLOGY_CLASSIFIER_AVAILABLE:
        print(f"Task {task_id}: Generating {gen_num} circuits with topology filter: {topology_filter}")
    elif topology_filter and not TOPOLOGY_CLASSIFIER_AVAILABLE:
        print(f"Task {task_id}: Warning: Topology filter '{topology_filter}' requested but classifier unavailable. Generating without filter.")
        topology_filter = None
    
    pbar = tqdm(total=gen_num, desc=f"Task {task_id}")
    
    while cnt < gen_num:
        circuit_id = f"{task_id}_{cnt+1}"
        circ = None
        attempt = 0
        
        while attempt < max_attempts_per_circuit:
            try:
                # Use topology-specific generators if filter is specified
                if topology_filter == "series":
                    # Determine component count
                    if num_components is None:
                        comp_count = random.randint(2, 5)
                    else:
                        comp_count = num_components
                    circ = gen_series_circuit(note, id=circuit_id, num_components=comp_count,
                                             symbolic=symbolic, rlc=rlc, no_meas=no_meas)
                elif topology_filter == "parallel":
                    # Determine component count
                    if num_components is None:
                        comp_count = random.randint(2, 4)
                    else:
                        comp_count = num_components
                    circ = gen_parallel_circuit(note, id=circuit_id, num_components=comp_count,
                                               symbolic=symbolic, rlc=rlc, no_meas=no_meas)
                elif topology_filter == "mesh":
                    # Use standard generator for mesh (complex circuits)
                    circ = gen_circuit(note, id=circuit_id, symbolic=symbolic, 
                                      simple_circuits=simple_circuits, 
                                      integrator=integrator, rlc=rlc, no_meas=no_meas)
                else:
                    # No filter, use standard generator
                    circ = gen_circuit(note, id=circuit_id, symbolic=symbolic, 
                                      simple_circuits=simple_circuits, 
                                      integrator=integrator, rlc=rlc, no_meas=no_meas)
                
                if circ and circ.valid:
                    # For series/parallel, topology is guaranteed by generator
                    # For mesh or no filter, verify topology if classifier available
                    if topology_filter in ["series", "parallel"]:
                        # Topology guaranteed by generator, proceed
                        pass
                    elif topology_filter == "mesh" and TOPOLOGY_CLASSIFIER_AVAILABLE:
                        # Verify mesh topology
                        try:
                            spice_code = circ._to_SPICE()
                            topology = classify_rlc_topology(spice_code)
                            if topology != "mesh":
                                # Not mesh, try again
                                attempt += 1
                                total_attempts += 1
                                skipped_count += 1
                                circ = None
                                continue
                        except Exception as e:
                            # If classification fails, skip this circuit
                            attempt += 1
                            total_attempts += 1
                            skipped_count += 1
                            circ = None
                            continue
                    
                    # Circuit is valid and matches filter (or no filter), proceed
                    break
            except Exception as e:
                print(f"Error generating circuit {circuit_id}: {e}")
                circ = None
            
            attempt += 1
            total_attempts += 1
        
        if not circ or not circ.valid:
            print(f"Task {task_id}: Failed to generate valid circuit {circuit_id} after {max_attempts_per_circuit} attempts")
            pbar.close()
            return
        
        try:
            latex_code = circ.to_latex()
            spice_code = circ._to_SPICE()
        except Exception as e:
            print(f"Error processing circuit {circuit_id}: {e}")
            skipped_count += 1
            continue

        print(f"Generating Latex code {circuit_id}...")
                                      
        print("\n\n```latex")
        print(latex_code)
        print("```\n\n")

        assert circ is not None and circ.valid
                                 
        with file_write_lock:
            with open(save_path.replace(".json", ".txt"), "a+", encoding='utf-8') as file:
                print(f"{circuit_id} valid, Saving {circuit_id}...", file=file)
            
            stat_info = {
                "num_nodes": len(circ.nodes),
                "num_branches": len(circ.branches),
                "num_resistors": len([1 for br in circ.branches if br['type'] == TYPE_RESISTOR]),
                "num_capacitors": len([1 for br in circ.branches if br['type'] == TYPE_CAPACITOR]),
                "num_inductors": len([1 for br in circ.branches if br['type'] == TYPE_INDUCTOR]),
                "num_voltage_sources": len([1 for br in circ.branches if br['type'] == TYPE_VOLTAGE_SOURCE]),
                "num_current_sources": len([1 for br in circ.branches if br['type'] == TYPE_CURRENT_SOURCE]),
                "num_controlled_sources": len([1 for br in circ.branches if br['type'] in [TYPE_VCCS, TYPE_VCVS, TYPE_CCCS, TYPE_CCVS]]),
                "num_shorts": len([1 for br in circ.branches if br['type'] == TYPE_SHORT]),
                "num_voltage_measurements": len([1 for br in circ.branches if br['type'] == TYPE_RESISTOR and br['measure'] == MEAS_TYPE_VOLTAGE]),
                "num_current_measurements": len([1 for br in circ.branches if br['type'] == TYPE_RESISTOR and br['measure'] == MEAS_TYPE_CURRENT]),
                "num_opamps": len([1 for br in circ.branches if br['type'] in [TYPE_OPAMP_INVERTING, TYPE_OPAMP_NONINVERTING, TYPE_OPAMP_BUFFER, TYPE_OPAMP_INTEGRATOR, TYPE_OPAMP_DIFFERENTIATOR, TYPE_OPAMP_SUMMING]]),
                "num_opamp_inverting": len([1 for br in circ.branches if br['type'] == TYPE_OPAMP_INVERTING]),
                "num_opamp_noninverting": len([1 for br in circ.branches if br['type'] == TYPE_OPAMP_NONINVERTING]),
                "num_opamp_buffer": len([1 for br in circ.branches if br['type'] == TYPE_OPAMP_BUFFER]),
                "num_opamp_integrator": len([1 for br in circ.branches if br['type'] == TYPE_OPAMP_INTEGRATOR]),
                "num_opamp_differentiator": len([1 for br in circ.branches if br['type'] == TYPE_OPAMP_DIFFERENTIATOR]),
                "num_opamp_summing": len([1 for br in circ.branches if br['type'] == TYPE_OPAMP_SUMMING]),
            }

            with open(save_path, "a+", encoding='utf-8') as f:
                new_item = {
                    "id": circuit_id,
                    "latex": latex_code,
                    "spice": spice_code,
                    "stat": stat_info
                }
                f.write(json.dumps(new_item, ensure_ascii=False) + "\n")
        
        cnt += 1
        pbar.update(1)
    
    pbar.close()
    
    if topology_filter:
        print(f"Task {task_id}: Generated {cnt} circuits matching {topology_filter} topology (total attempts: {total_attempts}, skipped: {skipped_count})")

def main(args):

    note = args.note
    gen_num = args.gen_num
    save_path = args.save_path
    num_proc = args.num_proc
    symbolic = args.symbolic
    simple_circuits = args.simple_circuits
    integrator = args.integrator
    rlc = args.rlc
    no_meas = args.no_meas
    topology_filter = args.topology

    use_concurrent = True

    # Create output directory if it doesn't exist
    save_dir = os.path.dirname(save_path)
    if save_dir and not os.path.exists(save_dir):
        os.makedirs(save_dir, exist_ok=True)
        print(f"Created output directory: {save_dir}")

    with open(save_path, "w", encoding='utf-8') as f:
        f.write("")

    if topology_filter:
        print(f"Topology filter enabled: {topology_filter}")
        print(f"Will generate until {gen_num} circuits matching {topology_filter} topology are created")
        if topology_filter in ["series", "parallel"]:
            print(f"Using topology-specific generator for {topology_filter} circuits")
            if args.num_components:
                print(f"Component count: {args.num_components} RLC components per circuit")
            else:
                print(f"Component count: random (2-5 for series, 2-4 for parallel)")
        elif topology_filter == "mesh" and not TOPOLOGY_CLASSIFIER_AVAILABLE:
            print("ERROR: Topology classifier not available. Cannot verify mesh topology.")
            print("Please ensure utils.circuit_classifier is accessible.")
            return

    if use_concurrent:
        with ThreadPoolExecutor(max_workers=num_proc) as executor:
            futures = []
            for i in range(1, num_proc+1):
                future = executor.submit(threading_task, i, i, note, gen_num // num_proc, save_path, 
                                       symbolic, simple_circuits, integrator, rlc, no_meas, topology_filter, args.num_components)
                futures.append(future)
            
            # Wait for all tasks to complete
            for future in futures:
                future.result()

    else:
        threads = []
        for i in range(1, num_proc+1):
            thread = threading.Thread(target=threading_task, args=(i, i, note, gen_num // num_proc, save_path, 
                                                                   symbolic, simple_circuits, integrator, rlc, no_meas, topology_filter, args.num_components))
            threads.append(thread)
            thread.start()

        for thread in threads:
            thread.join()
    pass

def stat(args):
    save_path = args.save_path
    
                                          
    if not os.path.exists(save_path):
        print("No data file found, skipping statistics")
        return
        
    with open(save_path, "r", encoding='utf-8') as f:
        lines = f.readlines()
        if not lines:
            print("No data found, skipping statistics")
            return
        data = [json.loads(line) for line in lines if line.strip()]
    
    if not data:
        print("No valid data found, skipping statistics")
        return
    
    stat_infos = {
        "num_nodes": [],
        "num_branches": [],
        "num_resistors": [],
        "num_capacitors": [],
        "num_inductors": [],
        "num_voltage_sources": [],
        "num_current_sources": [],
        "num_controlled_sources": [],
        "num_shorts": [],
        "num_voltage_measurements": [],
        "num_current_measurements": [],
        "num_opamps": [],
        "num_opamp_inverting": [],
        "num_opamp_noninverting": [],
        "num_opamp_buffer": [],
        "num_opamp_integrator": [],
        "num_opamp_differentiator": [],
        "num_opamp_summing": [],
    }
    stat_results = {
        "args": vars(args),
        "num_nodes": {},
        "num_branches": {},
        "num_resistors": {},
        "num_capacitors": {},
        "num_inductors": {},
        "num_voltage_sources": {},
        "num_current_sources": {},
        "num_controlled_sources": {},
        "num_shorts": {},
        "num_voltage_measurements": {},
        "num_current_measurements": {},
        "num_opamps": {},
        "num_opamp_inverting": {},
        "num_opamp_noninverting": {},
        "num_opamp_buffer": {},
        "num_opamp_integrator": {},
        "num_opamp_differentiator": {},
        "num_opamp_summing": {},
    }
    for item in data:
        stat_info = item["stat"]
        for key in stat_info:
            stat_infos[key].append(stat_info[key])
    
    for key in stat_infos:
        if len(stat_infos[key]) > 0:
            print(f"{key}:\n\tmean: {np.mean(stat_infos[key])}\n\tstd: {np.std(stat_infos[key])}\n\tmax: {np.max(stat_infos[key])}\n\tmin: {np.min(stat_infos[key])}\n")
            mmean = float(np.mean(stat_infos[key]))
            sstd = float(np.std(stat_infos[key]))
            mmax = float(np.max(stat_infos[key]))
            mmin = float(np.min(stat_infos[key]))

            stat_results[key] = {
                "mean": mmean,
                "std": sstd,
                "max": mmax,
                "min": mmin
            }
        else:
            print(f"{key}: No data")
            stat_results[key] = {"mean": 0, "std": 0, "max": 0, "min": 0}
    
    with open(save_path.replace(".json", "_stat.json"), "w", encoding='utf-8') as f:
        f.write(json.dumps(stat_results, ensure_ascii=False, indent=4))
    

if __name__ == '__main__':
    args = parse_args()
    main(args)
    stat(args)