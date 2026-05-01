import osmnx as ox
import networkx as nx
import folium
from folium import plugins
import os
import pickle

GRAPH_PATH = "data/karachi_graph.pkl"

def get_karachi_graph():
    if not os.path.exists('data'):
        os.makedirs('data')
        
    if os.path.exists(GRAPH_PATH):
        try:
            with open(GRAPH_PATH, 'rb') as f:
                G = pickle.load(f)
            return G
        except Exception as e:
            print(f"Error loading graph: {e}")
            
    print("Downloading primary road network for the entirety of Karachi...")
    G = ox.graph_from_place(
        "Karachi, Pakistan", 
        network_type="drive",
        custom_filter='["highway"~"primary|secondary|tertiary|trunk|motorway"]'
    )
    
    largest_cc = max(nx.strongly_connected_components(G), key=len)
    G = G.subgraph(largest_cc).copy()
    
    G = ox.add_edge_speeds(G)
    G = ox.add_edge_travel_times(G)
    
    with open(GRAPH_PATH, 'wb') as f:
        pickle.dump(G, f)
        
    return G

def get_nearest_node(G, point):
    return ox.distance.nearest_nodes(G, X=point[1], Y=point[0])

def create_folium_map(G, path=None, start_coords=None, end_coords=None, alt_path=None):
    center_lat, center_lon = 24.8607, 67.0011
    zoom = 12
    
    if start_coords and end_coords:
        center_lat = (start_coords[0] + end_coords[0]) / 2
        center_lon = (start_coords[1] + end_coords[1]) / 2
        zoom = 13
    elif start_coords:
        center_lat, center_lon = start_coords
        zoom = 14
        
    m = folium.Map(location=[center_lat, center_lon], zoom_start=zoom, tiles='CartoDB dark_matter', control_scale=True)
    m.add_child(folium.LatLngPopup())
    
    if alt_path:
        alt_route_coords = [(G.nodes[node]['y'], G.nodes[node]['x']) for node in alt_path]
        plugins.AntPath(
            locations=alt_route_coords,
            dash_array=[10, 20],
            delay=1000,
            color='#6B7280',
            pulse_color='#FFFFFF',
            weight=5,
            opacity=0.6,
            tooltip='Alternative Route'
        ).add_to(m)
    
    if path:
        segments = []
        current_color = None
        current_segment = []
        
        for i in range(len(path) - 1):
            u = path[i]
            v = path[i+1]
            edge_data = G.get_edge_data(u, v)[0]
            color = '#10B981'
            if 'traffic_level' in edge_data:
                traffic = edge_data['traffic_level']
                if traffic > 2.5:
                    color = '#EF4444'
                elif traffic > 1.5:
                    color = '#F59E0B'
            node_u = (G.nodes[u]['y'], G.nodes[u]['x'])
            node_v = (G.nodes[v]['y'], G.nodes[v]['x'])
            if color == current_color:
                current_segment.append(node_v)
            else:
                if current_segment:
                    segments.append((current_color, current_segment))
                current_color = color
                current_segment = [node_u, node_v]
        if current_segment:
            segments.append((current_color, current_segment))
        for color, coords in segments:
            plugins.AntPath(
                locations=coords,
                dash_array=[10, 15],
                delay=800,
                color=color,
                pulse_color='#FFFFFF',
                weight=7,
                opacity=0.9
            ).add_to(m)

    if start_coords:
        folium.CircleMarker(
            location=start_coords,
            radius=8,
            color='#10B981',
            fill=True,
            fill_color='#10B981',
            fill_opacity=1,
            popup='Start Location',
            tooltip='Start'
        ).add_to(m)
        folium.CircleMarker(
            location=start_coords,
            radius=20,
            color='#10B981',
            fill=True,
            fill_color='#10B981',
            fill_opacity=0.2,
            weight=0
        ).add_to(m)
        
    if end_coords:
        folium.CircleMarker(
            location=end_coords,
            radius=8,
            color='#EF4444',
            fill=True,
            fill_color='#EF4444',
            fill_opacity=1,
            popup='Destination',
            tooltip='Destination'
        ).add_to(m)
        folium.CircleMarker(
            location=end_coords,
            radius=20,
            color='#EF4444',
            fill=True,
            fill_color='#EF4444',
            fill_opacity=0.2,
            weight=0
        ).add_to(m)
        
    return m
