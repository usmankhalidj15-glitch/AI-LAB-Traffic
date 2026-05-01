# Karachi Smart Traffic Routing System 🚦

A production-quality Python application that solves traffic congestion in Karachi using the **A* (A-Star) algorithm** combined with **Machine Learning** for traffic prediction.

## Features

- **A* Pathfinding**: Calculates the most optimal route using cost formula `f(n) = g(n) + h(n)`
  - `g(n)`: Dynamic travel time considering predicted traffic.
  - `h(n)`: Haversine distance heuristic.
- **Machine Learning Integration**: A Random Forest model predicts traffic multipliers based on the time of day, road type, and historical congestion data.
- **Interactive Maps**: Real Karachi road networks loaded via `OSMnx` and visualized interactively using `Folium`.
- **Modern UI**: Clean, responsive dashboard built with `Streamlit`.
- **Traffic Visualization**: Color-coded routes indicating congestion levels (Green/Orange/Red).
- **Alternative Routes**: Suggests secondary paths by penalizing heavy traffic zones.

## Project Structure

- `main.py` - Entry point for the Streamlit dashboard and UI.
- `astar.py` - Core logic for A* pathfinding and alternative route generation.
- `map_utils.py` - Handles map downloading, graph processing, and Folium rendering.
- `traffic_model.py` - ML model generation, training, and prediction logic.
- `data/` - Directory for cached graphs and trained models (generated on first run).
- `requirements.txt` - Python dependencies.

## Prerequisites & Installation

1. Clone or download this repository.
2. Ensure you have Python 3.9+ installed.
3. Install the required dependencies:

```bash
pip install -r requirements.txt
```

> **Note for Windows Users**: `osmnx` requires geospatial libraries (`geopandas`, `shapely`, `fiona`). If you encounter errors during installation via pip, it is highly recommended to use Conda:
> `conda install -c conda-forge osmnx`

## How to Run

Run the application using Streamlit:

```bash
streamlit run main.py
```

The app will download the Karachi road network graph and train the ML model on the first run (this may take a couple of minutes depending on your internet connection). Subsequent runs will be very fast as the data is cached locally.

## How it Works

1. **Graph Initialization**: The app fetches a 20km radius of drivable roads around Central Karachi using OpenStreetMap data, encompassing the entire city.
2. **ML Prediction**: When a departure time is selected, the Random Forest model evaluates every edge (road segment) and assigns a traffic multiplier.
3. **Weight Adjustment**: The base travel time of each road is multiplied by the traffic factor.
4. **Pathfinding**: The A* algorithm explores the graph, heavily prioritizing roads with low traversal cost (`g(n)`) while aiming directly towards the destination using the Haversine heuristic (`h(n)`).
5. **Visualization**: The resulting path is parsed and drawn over an interactive map, with each segment colored according to its traffic density.
