import osmnx as ox
import networkx as nx
import folium
from folium import plugins
import os
import pickle

GRAPH_PATH = "data/karachi_graph_v3.pkl"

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
            
    print("Downloading comprehensive road network for Karachi...")
    # Extreme filter to ensure all possible connections are captured
    G = ox.graph_from_place(
        "Karachi, Pakistan", 
        network_type="drive",
        custom_filter='["highway"~"primary|secondary|tertiary|trunk|motorway|unclassified|residential|living_street|road|service|track"]'
    )
    
    # Using strongly connected components to guarantee two-way accessibility for a perfect A*
    largest_cc = max(nx.strongly_connected_components(G), key=len)
    G = G.subgraph(largest_cc).copy()
    
    # Karachi specific speed defaults (km/h)
    hwy_speeds = {
        'motorway': 100,
        'trunk': 80,
        'primary': 60,
        'secondary': 50,
        'tertiary': 40,
        'unclassified': 30,
        'residential': 25,
        'service': 20
    }
    G = ox.add_edge_speeds(G, hwy_speeds=hwy_speeds)
    G = ox.add_edge_travel_times(G)
    
    with open(GRAPH_PATH, 'wb') as f:
        pickle.dump(G, f)
        
    return G

def get_nearest_node(G, point):
    return ox.distance.nearest_nodes(G, X=point[1], Y=point[0])

def create_folium_map(G, path=None, start_coords=None, end_coords=None, alt_path=None, explored_nodes=None):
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

    if explored_nodes:
        # Visualize exploration as a search tree
        max_order = len(explored_nodes)
        for parent, current, order in explored_nodes:
            u_node = G.nodes[parent]
            v_node = G.nodes[current]
            
            # For exploration, we use straight lines to keep it fast
            hue = 240 - (order / max_order * 180) if max_order > 0 else 240
            folium.PolyLine(
                locations=[[u_node['y'], u_node['x']], [v_node['y'], v_node['x']]],
                color=f"hsl({hue}, 100%, 50%)",
                weight=1,
                opacity=0.4
            ).add_to(m)

    def get_route_geometry(route_nodes):
        route_coords = []
        for i in range(len(route_nodes) - 1):
            u, v = route_nodes[i], route_nodes[i+1]
            data = G.get_edge_data(u, v)
            if data:
                # Pick the best edge (usually key 0)
                edge = data[0]
                if 'geometry' in edge:
                    # Geometry is a LineString, we extract coordinates
                    coords = list(edge['geometry'].coords)
                    # OSMnx uses (lon, lat), folium uses (lat, lon)
                    route_coords.extend([[c[1], c[0]] for c in coords])
                else:
                    route_coords.append([G.nodes[u]['y'], G.nodes[u]['x']])
                    route_coords.append([G.nodes[v]['y'], G.nodes[v]['x']])
        return route_coords

    if alt_path:
        alt_coords = get_route_geometry(alt_path)
        if alt_coords:
            plugins.AntPath(
                locations=alt_coords,
                dash_array=[10, 20],
                delay=1000,
                color='#6B7280',
                pulse_color='#FFFFFF',
                weight=4,
                opacity=0.6,
                tooltip='Alternative Route'
            ).add_to(m)
    
    if path:
        # 1. Add solid connection from click point to first node
        if start_coords:
            first_node = G.nodes[path[0]]
            folium.PolyLine(
                locations=[start_coords, [first_node['y'], first_node['x']]],
                color='#10B981', weight=8, opacity=0.9
            ).add_to(m)
            
        # 2. Add main route with geometry
        segments = []
        current_color = None
        current_coords = []
        
        for i in range(len(path) - 1):
            u, v = path[i], path[i+1]
            edge_data = G.get_edge_data(u, v)[0]
            
            # Determine color based on traffic
            color = '#10B981'
            if 'traffic_level' in edge_data:
                traffic = edge_data['traffic_level']
                if traffic > 2.5: color = '#EF4444'
                elif traffic > 1.5: color = '#F59E0B'
            
            # Get edge geometry
            edge_coords = []
            if 'geometry' in edge_data:
                edge_coords = [[c[1], c[0]] for c in list(edge_data['geometry'].coords)]
            else:
                edge_coords = [[G.nodes[u]['y'], G.nodes[u]['x']], [G.nodes[v]['y'], G.nodes[v]['x']]]
            
            if color == current_color:
                current_coords.extend(edge_coords)
            else:
                if current_coords:
                    segments.append((current_color, current_coords))
                current_color = color
                current_coords = edge_coords
                
        if current_coords:
            segments.append((current_color, current_coords))
            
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

        # 3. Add solid connection from last node to destination click point
        if end_coords:
            last_node = G.nodes[path[-1]]
            folium.PolyLine(
                locations=[[last_node['y'], last_node['x']], end_coords],
                color='#EF4444', weight=8, opacity=0.9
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
