"""Circuit topology classifier for RLC circuits.

Classifies circuits as series, parallel, or mesh based on netlist analysis.
"""

import re
import networkx as nx
from typing import Dict, Set, Tuple, List


def parse_netlist(netlist: str) -> List[Tuple[str, str, str]]:
    """Parse netlist to extract components and their node connections.
    
    Args:
        netlist: SPICE netlist string
        
    Returns:
        List of tuples (component_name, node1, node2)
    """
    components = []
    lines = netlist.strip().split('\n')
    
    for line in lines:
        line = line.strip()
        # Skip comments, empty lines, and simulation/control commands
        if not line or line.startswith('*') or line.startswith('.'):
            continue
        
        # Skip simulation commands (ac, dc, tran, etc.)
        parts = line.split()
        if len(parts) > 0 and parts[0].lower() in ['ac', 'dc', 'tran', 'op', 'print', 'plot', 'control', 'endc', 'end']:
            continue
        
        # Remove inline comments
        if '*' in line:
            line = line[:line.index('*')]
        
        # Parse component line: NAME NODE1 NODE2 [VALUE]
        parts = line.split()
        if len(parts) >= 3:
            comp_name = parts[0]
            node1 = parts[1]
            node2 = parts[2]
            # Skip if component name looks like a simulation command
            if comp_name.lower() in ['ac', 'dc', 'tran', 'op', 'print', 'plot', 'control', 'endc', 'end']:
                continue
            components.append((comp_name, node1, node2))
    
    return components


def build_circuit_graph(components: List[Tuple[str, str, str]]) -> nx.Graph:
    """Build undirected graph from circuit components.
    
    Args:
        components: List of (component_name, node1, node2) tuples
        
    Returns:
        NetworkX graph with nodes as vertices and components as edges
    """
    G = nx.Graph()
    
    for comp_name, node1, node2 in components:
        # Add nodes if they don't exist
        G.add_node(node1)
        G.add_node(node2)
        # Add edge representing the component
        G.add_edge(node1, node2, component=comp_name)
    
    return G


def is_series_topology(components: List[Tuple[str, str, str]], graph: nx.Graph) -> bool:
    """Check if circuit has series topology.
    
    Series: Linear chain where each component connects sequentially.
    All components form a single path.
    
    Args:
        components: List of components
        graph: Circuit graph
        
    Returns:
        True if series topology
    """
    if len(components) <= 1:
        return True
    
    # Series topology: graph is a path (linear chain)
    # Check if graph is a path graph
    if not nx.is_connected(graph):
        return False
    
    # Count nodes with degree > 2 (junctions)
    # In a series circuit, only endpoints have degree 1, all others have degree 2
    degrees = dict(graph.degree())
    nodes_with_degree_gt_2 = [n for n, d in degrees.items() if d > 2]
    
    # Series: at most 2 nodes with degree 1 (endpoints), rest have degree 2
    nodes_with_degree_1 = [n for n, d in degrees.items() if d == 1]
    
    # True series: exactly 2 nodes with degree 1, all others degree 2
    return len(nodes_with_degree_1) == 2 and len(nodes_with_degree_gt_2) == 0


def is_parallel_topology(components: List[Tuple[str, str, str]], graph: nx.Graph) -> bool:
    """Check if circuit has parallel topology.
    
    Parallel: Multiple components share the same two nodes.
    All components connect between the same pair of nodes.
    
    Args:
        components: List of components
        graph: Circuit graph
        
    Returns:
        True if parallel topology
    """
    if len(components) <= 1:
        return False
    
    # Parallel: all components connect the same two nodes
    # Graph should have exactly 2 nodes with multiple edges between them
    if len(graph.nodes()) != 2:
        return False
    
    # Check if all edges connect the same two nodes
    nodes = list(graph.nodes())
    if len(nodes) != 2:
        return False
    
    node1, node2 = nodes
    # Count edges between these two nodes
    edge_count = graph.number_of_edges(node1, node2)
    
    # Parallel: all components are edges between the same two nodes
    return edge_count == len(components)


def classify_rlc_topology(netlist: str) -> str:
    """Classify RLC circuit topology from netlist.
    
    Args:
        netlist: SPICE netlist string
        
    Returns:
        Topology classification: "series", "parallel", or "mesh"
    """
    try:
        # Parse netlist
        components = parse_netlist(netlist)
        
        if not components:
            return "mesh"  # Default for empty/invalid
        
        if len(components) == 1:
            return "series"  # Single component is trivially series
        
        # Build graph
        graph = build_circuit_graph(components)
        
        # Check topology types in order of specificity
        if is_parallel_topology(components, graph):
            return "parallel"
        elif is_series_topology(components, graph):
            return "series"
        else:
            # Default to mesh for complex topologies
            return "mesh"
            
    except Exception as e:
        # On error, default to mesh (most general)
        return "mesh"


def is_simple_loop(components: List[Tuple[str, str, str]], graph: nx.Graph) -> bool:
    """Check if circuit is a simple loop (components in series around a loop).
    
    A simple loop has all nodes with degree 2, forming a cycle.
    This represents components in series around a loop.
    
    Args:
        components: List of components
        graph: Circuit graph
        
    Returns:
        True if simple loop topology
    """
    if len(components) < 3:
        return False
    
    if not nx.is_connected(graph):
        return False
    
    # Simple loop: all nodes have degree 2 (forms a cycle)
    degrees = dict(graph.degree())
    nodes_with_degree_2 = [n for n, d in degrees.items() if d == 2]
    nodes_with_degree_not_2 = [n for n, d in degrees.items() if d != 2]
    
    # All nodes have degree 2 = simple loop (series around a loop)
    return len(nodes_with_degree_not_2) == 0


def get_difficulty_level(topology: str, netlist: str = None) -> str:
    """Map topology to difficulty level.
    
    Args:
        topology: "series", "parallel", or "mesh"
        netlist: Optional netlist string to check for simple loops
        
    Returns:
        Difficulty level: "easy", "medium", or "hard"
    """
    # If topology is mesh, check if it's a simple loop (components in series around loop)
    if topology == "mesh" and netlist:
        try:
            components = parse_netlist(netlist)
            graph = build_circuit_graph(components)
            if is_simple_loop(components, graph):
                return "easy"  # Simple loop = components in series around loop = easy
        except Exception:
            pass
    
    mapping = {
        "series": "easy",
        "parallel": "medium",
        "mesh": "hard"
    }
    return mapping.get(topology, "hard")

