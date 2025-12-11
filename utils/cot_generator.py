"""Chain-of-Thought (COT) step generator for RLC circuit analysis.

Generates difficulty-specific reasoning steps based on circuit topology.
"""

from typing import Dict, List, Optional


def generate_difficulty_specific_steps(
    topology: str,
    circuit_data: Dict,
    netlist: str
) -> str:
    """Generate difficulty-specific COT reasoning steps.
    
    Args:
        topology: Circuit topology ("series", "parallel", or "mesh")
        circuit_data: Dictionary with circuit information (components, voltage_sources, etc.)
        netlist: SPICE netlist string
        
    Returns:
        Formatted reasoning steps as a string
    """
    components = circuit_data.get('components', [])
    voltage_sources = circuit_data.get('voltage_sources', [])
    
    if topology == "series":
        return _generate_series_steps(components, voltage_sources, netlist)
    elif topology == "parallel":
        return _generate_parallel_steps(components, voltage_sources, netlist)
    else:  # mesh
        return _generate_mesh_steps(components, voltage_sources, netlist)


def _generate_series_steps(components: List[str], voltage_sources: List, netlist: str) -> str:
    """Generate reasoning steps for series (easy) topology."""
    steps = [
        "**Step 1: Identify Circuit Topology**",
        "This circuit has a SERIES topology (difficulty: EASY).",
        "All components are connected sequentially in a linear chain.",
        "",
        "**Step 2: Identify Components**",
        f"Components in series: {', '.join(components) if components else 'N/A'}",
        "",
        "**Step 3: Calculate Total Impedance**",
        "For series circuits, impedances add directly:",
        "Z_total = Z1 + Z2 + Z3 + ...",
        "",
        "For each component type:",
        "- Resistor R: Z_R = R",
        "- Capacitor C: Z_C = 1/(s*C)",
        "- Inductor L: Z_L = s*L",
        "",
        "**Step 4: Apply Voltage Divider**",
        "The transfer function H(s) = V_out(s) / V_in(s) is:",
        "H(s) = Z_output / Z_total",
        "",
        "where Z_output is the impedance of the output component(s).",
        "",
        "**Step 5: Simplify Expression**",
        "Simplify the final expression to standard form.",
    ]
    return "\n".join(steps)


def _generate_parallel_steps(components: List[str], voltage_sources: List, netlist: str) -> str:
    """Generate reasoning steps for parallel (medium) topology."""
    steps = [
        "**Step 1: Identify Circuit Topology**",
        "This circuit has a PARALLEL topology (difficulty: MEDIUM).",
        "Multiple components share the same two nodes.",
        "",
        "**Step 2: Identify Parallel Branches**",
        f"Components in parallel: {', '.join(components) if components else 'N/A'}",
        "",
        "**Step 3: Calculate Admittances**",
        "For parallel circuits, work with admittances (Y = 1/Z):",
        "",
        "For each branch:",
        "- Resistor R: Y_R = 1/R = G (conductance)",
        "- Capacitor C: Y_C = s*C",
        "- Inductor L: Y_L = 1/(s*L)",
        "",
        "**Step 4: Sum Admittances**",
        "Total admittance: Y_total = Y1 + Y2 + Y3 + ...",
        "",
        "**Step 5: Convert to Impedance**",
        "Total impedance: Z_total = 1 / Y_total",
        "",
        "**Step 6: Apply Current/Voltage Relationships**",
        "Use Kirchhoff's current law (KCL) at nodes:",
        "- Sum of currents entering a node = Sum of currents leaving",
        "",
        "For voltage relationships:",
        "- All parallel branches have the same voltage across them",
        "",
        "**Step 7: Derive Transfer Function**",
        "H(s) = V_out(s) / V_in(s) = Z_output / Z_total",
        "",
        "**Step 8: Simplify Expression**",
        "Simplify the final expression to standard form.",
    ]
    return "\n".join(steps)


def _generate_mesh_steps(components: List[str], voltage_sources: List, netlist: str) -> str:
    """Generate reasoning steps for mesh (hard) topology."""
    steps = [
        "**Step 1: Identify Circuit Topology**",
        "This circuit has a MESH topology (difficulty: HARD).",
        "The circuit contains multiple independent loops and nodes.",
        "",
        "**Step 2: Identify All Components and Nodes**",
        f"Components: {', '.join(components) if components else 'N/A'}",
        "",
        "**Step 3: Set Up Modified Nodal Analysis (MNA)**",
        "MNA is the systematic method for analyzing complex circuits:",
        "",
        "1. Identify all nodes (except ground/reference node)",
        "2. Write KCL equations for each node",
        "3. Write component equations (V-I relationships)",
        "",
        "**Step 4: Form System Matrix**",
        "The MNA equations form a system:",
        "",
        "[Y] [V] = [I]",
        "",
        "where:",
        "- [Y] is the admittance matrix",
        "- [V] is the vector of node voltages",
        "- [I] is the vector of current sources",
        "",
        "**Step 5: Build Admittance Matrix**",
        "For each component:",
        "- Resistor R between nodes i and j:",
        "  Y[i][i] += 1/R, Y[j][j] += 1/R",
        "  Y[i][j] -= 1/R, Y[j][i] -= 1/R",
        "",
        "- Capacitor C between nodes i and j:",
        "  Y[i][i] += s*C, Y[j][j] += s*C",
        "  Y[i][j] -= s*C, Y[j][i] -= s*C",
        "",
        "- Inductor L between nodes i and j:",
        "  Y[i][i] += 1/(s*L), Y[j][j] += 1/(s*L)",
        "  Y[i][j] -= 1/(s*L), Y[j][i] -= 1/(s*L)",
        "",
        "**Step 6: Solve System**",
        "Solve for node voltages using:",
        "- Cramer's rule (for small systems)",
        "- Matrix inversion: [V] = [Y]^(-1) [I]",
        "- Gaussian elimination",
        "",
        "**Step 7: Extract Transfer Function**",
        "H(s) = V_out(s) / V_in(s)",
        "",
        "where V_out is the voltage at the output node",
        "and V_in is the voltage source.",
        "",
        "**Step 8: Simplify Expression**",
        "Simplify the final expression to standard form.",
    ]
    return "\n".join(steps)

