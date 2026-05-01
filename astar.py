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

def astar_path(G, source, target, weight='weight'):
    def heuristic(u, v):
        u_lat = G.nodes[u]['y']
        u_lon = G.nodes[u]['x']
        v_lat = G.nodes[v]['y']
        v_lon = G.nodes[v]['x']
        dist = haversine_distance(u_lat, u_lon, v_lat, v_lon)
        return dist / 27.7

    try:
        path = nx.astar_path(G, source, target, heuristic=heuristic, weight=weight)
        total_time = 0
        total_dist = 0
        for i in range(len(path) - 1):
            u = path[i]
            v = path[i+1]
            edge_data = G.get_edge_data(u, v)[0]
            total_time += edge_data.get('weight', 0)
            total_dist += edge_data.get('length', 0)
        return path, total_time, total_dist
    except nx.NetworkXNoPath:
        return None, 0, 0
        
def get_alternative_path(G, source, target, main_path, weight='weight'):
    if not main_path:
        return None, 0, 0
        
    original_weights = {}
    for i in range(len(main_path) - 1):
        u = main_path[i]
        v = main_path[i+1]
        for k in G[u][v]:
            original_weights[(u, v, k)] = G[u][v][k].get(weight, 1)
            G[u][v][k][weight] = original_weights[(u, v, k)] * 5.0
            
    alt_path, alt_time, alt_dist = astar_path(G, source, target, weight=weight)
    
    for (u, v, k), w in original_weights.items():
        G[u][v][k][weight] = w
        
    if alt_path == main_path:
        return None, 0, 0
        
    return alt_path, alt_time, alt_dist
