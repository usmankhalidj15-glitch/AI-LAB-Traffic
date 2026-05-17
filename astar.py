import networkx as nx
import math
from traffic_model import predict_traffic_batch

def haversine_distance(lat1, lon1, lat2, lon2):
    R = 6371000
    phi_1 = math.radians(lat1)
    phi_2 = math.radians(lat2)
    delta_phi = math.radians(lat2 - lat1)
    delta_lambda = math.radians(lon2 - lon1)

    a = math.sin(delta_phi / 2.0) ** 2 + \
        math.cos(phi_1) * math.cos(phi_2) * \
        math.sin(delta_lambda / 2.0) ** 2
    
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return R * c

def update_graph_traffic(G, model, hour, day_of_week=0, weather_condition=0):
    edges = []
    hours = []
    days = []
    weathers = []
    base_times = []
    
    for u, v, k, data in G.edges(keys=True, data=True):
        base_time = data.get('travel_time', data.get('length', 10) / 10.0)
        edges.append((u, v, k, data))
        hours.append(hour)
        days.append(day_of_week)
        weathers.append(weather_condition)
        base_times.append(base_time)
        
    multipliers = predict_traffic_batch(model, hours, days, weathers)
    
    for i, (u, v, k, data) in enumerate(edges):
        multiplier = multipliers[i]
        data['traffic_level'] = multiplier
        data['weight'] = base_times[i] * multiplier

def astar_path(G, source, target, weight='weight', return_exploration=False):
    """
    Enhanced A* implementation with exploration tracking.
    Using a safer heuristic divisor (35.0 m/s ~ 126 km/h) to ensure admissibility.
    """
    def heuristic(u, v):
        u_lat = G.nodes[u]['y']
        u_lon = G.nodes[u]['x']
        v_lat = G.nodes[v]['y']
        v_lon = G.nodes[v]['x']
        dist = haversine_distance(u_lat, u_lon, v_lat, v_lon)
        
        if weight == 'length':
            # For distance-based routing, the straight-line distance is the 
            # perfect admissible heuristic (always <= actual road distance).
            return dist
        else:
            # For time-based routing, we divide by the maximum possible speed
            # (35 m/s) to get a safe underestimate of travel time.
            return dist / 35.0

    if not return_exploration:
        try:
            path = nx.astar_path(G, source, target, heuristic=heuristic, weight=weight)
            total_time = 0
            total_dist = 0
            for i in range(len(path) - 1):
                u, v = path[i], path[i+1]
                edge_data = G.get_edge_data(u, v)
                best_edge = min(edge_data.values(), key=lambda x: x.get(weight, float('inf')))
                total_time += best_edge.get(weight, 0)
                total_dist += best_edge.get('length', 0)
            return path, total_time, total_dist
        except nx.NetworkXNoPath:
            return None, 0, 0

    # Manual implementation for exploration tracking (Traversal Visualization)
    import heapq
    queue = [(heuristic(source, target), 0, source, None)]
    enqueued = {source: 0}
    came_from = {source: None}
    explored_edges = [] # List of (parent, node, order)
    visited_nodes = set()
    
    while queue:
        f, g, current, parent = heapq.heappop(queue)
        
        if current in visited_nodes:
            continue
        visited_nodes.add(current)
            
        if parent is not None:
            explored_edges.append((parent, current, len(explored_edges)))
        
        if current == target:
            path = []
            curr = target
            while curr is not None:
                path.append(curr)
                curr = came_from[curr]
            path.reverse()
            
            total_dist = 0
            for i in range(len(path)-1):
                u, v = path[i], path[i+1]
                edge_data = G.get_edge_data(u, v)
                total_dist += min(d.get('length', 0) for d in edge_data.values())
            return path, g, total_dist, explored_edges

        for neighbor in G.neighbors(current):
            edge_data = G.get_edge_data(current, neighbor)
            min_weight = min(data.get(weight, float('inf')) for data in edge_data.values())
            
            new_g = g + min_weight
            if neighbor not in enqueued or new_g < enqueued[neighbor]:
                enqueued[neighbor] = new_g
                f = new_g + heuristic(neighbor, target)
                came_from[neighbor] = current
                heapq.heappush(queue, (f, new_g, neighbor, current))
                
    return None, 0, 0, explored_edges
        
def dijkstra_path(G, source, target, weight='weight'):
    """
    Standard Dijkstra implementation for baseline comparison.
    """
    try:
        path = nx.shortest_path(G, source, target, weight=weight)
        total_time = 0
        total_dist = 0
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            edge_data = G.get_edge_data(u, v)
            best_edge = min(edge_data.values(), key=lambda x: x.get(weight, float('inf')))
            total_time += best_edge.get(weight, 0)
            total_dist += best_edge.get('length', 0)
        return path, total_time, total_dist
    except nx.NetworkXNoPath:
        return None, 0, 0

def get_alternative_path(G, source, target, main_path, weight='weight'):
    if not main_path:
        return None, 0, 0
        
    original_weights = {}
    for i in range(len(main_path) - 1):
        u, v = main_path[i], main_path[i+1]
        if G.has_edge(u, v):
            for k, data in G[u][v].items():
                original_weights[(u, v, k)] = data.get(weight, 1)
                # Heavy penalty to force a different route
                G[u][v][k][weight] = original_weights[(u, v, k)] * 100.0
            
    # Find 2nd best path using Dijkstra (optimal baseline)
    alt_path, _, _ = dijkstra_path(G, source, target, weight=weight)
    
    # Restore original weights
    for (u, v, k), w in original_weights.items():
        G[u][v][k][weight] = w
        
    if not alt_path or alt_path == main_path:
        return None, 0, 0
        
    # Recalculate costs
    alt_time = 0
    alt_dist = 0
    for i in range(len(alt_path) - 1):
        u, v = alt_path[i], alt_path[i+1]
        edge_data = G.get_edge_data(u, v)
        best_edge = min(edge_data.values(), key=lambda x: x.get(weight, float('inf')))
        alt_time += best_edge.get(weight, 0)
        alt_dist += best_edge.get('length', 0)
        
    return alt_path, alt_time, alt_dist
