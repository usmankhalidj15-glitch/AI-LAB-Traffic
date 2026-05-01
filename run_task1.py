from map_utils import get_karachi_graph, get_nearest_node
from astar import astar_path, get_alternative_path
import time

def run_task1():
    print("="*50)
    print("TASK 1: STATIC A* PATHFINDING ALGORITHM")
    print("="*50)
    
    print("\n[1] Initializing Karachi Road Network...")
    G = get_karachi_graph()
    
    start_coords = (24.8596, 67.0084)
    end_coords = (24.8197, 67.0267)
    
    print(f"\n[2] Setting Start: {start_coords}")
    print(f"    Setting Destination: {end_coords}")
    
    start_node = get_nearest_node(G, start_coords)
    end_node = get_nearest_node(G, end_coords)
    
    for u, v, k, data in G.edges(keys=True, data=True):
        data['weight'] = data.get('travel_time', data.get('length', 10) / 10.0)
        data['traffic_level'] = 1.0
        
    print("\n[3] Executing A* Algorithm...")
    start_time = time.time()
    path, total_time, total_dist = astar_path(G, start_node, end_node)
    end_time = time.time()
    
    if path:
        print(f"\nSUCCESS: Path found!")
        print(f"--- Statistics ---")
        print(f"Nodes in Path: {len(path)}")
        print(f"Total Distance: {total_dist/1000:.2f} km")
        print(f"Estimated Travel Time: {total_time/60:.2f} minutes")
        print(f"Computation Time: {(end_time - start_time)*1000:.2f} ms")
        
        print("\n[4] Generating Alternative Route...")
        alt_path, alt_time, alt_dist = get_alternative_path(G, start_node, end_node, path)
        if alt_path:
            print(f"Alternative route found ({alt_time/60:.2f} mins).")
        else:
            print("No significant alternative route found.")
    else:
        print("\nFAILED: No path could be found between the selected points.")

    print("\nDone!")

if __name__ == "__main__":
    run_task1()
