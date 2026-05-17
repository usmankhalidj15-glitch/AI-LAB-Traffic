import streamlit as st
import folium
from streamlit_folium import st_folium
from map_utils import get_karachi_graph, get_nearest_node, create_folium_map
from traffic_model import load_or_train_model, get_model_info
from astar import update_graph_traffic, astar_path, dijkstra_path, get_alternative_path
import datetime
import os
import pandas as pd
import numpy as np

st.set_page_config(page_title="Karachi A* Smart Router", page_icon="🧭", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .block-container {
        padding: 0rem !important;
        max-width: 100% !important;
        overflow: visible !important;
    }
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }
    
    [data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.75) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.1) !important;
        box-shadow: 4px 0 24px rgba(0,0,0,0.5) !important;
    }
    
    [data-testid="stSidebar"]::-webkit-scrollbar {
        display: none;
    }
    
    .stButton>button {
        width: 100%;
        border-radius: 12px;
        font-weight: 800;
        font-size: 1.1rem;
        background: linear-gradient(135deg, #2563EB, #3B82F6);
        color: white;
        border: none;
        padding: 12px;
        box-shadow: 0 4px 15px rgba(37, 99, 235, 0.4);
        transition: all 0.3s ease;
        pointer-events: auto !important;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(37, 99, 235, 0.6);
    }
    
    .floating-cards-container {
        position: absolute;
        top: 30px;
        right: 30px;
        z-index: 99999;
        display: flex;
        flex-direction: column;
        gap: 15px;
        pointer-events: auto;
    }
    .glass-card {
        background: rgba(15, 23, 42, 0.85);
        backdrop-filter: blur(20px);
        -webkit-backdrop-filter: blur(20px);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 20px;
        width: 300px;
        color: white;
        box-shadow: 0 8px 32px rgba(0, 0, 0, 0.5);
        pointer-events: auto;
        animation: slideIn 0.5s ease-out forwards;
        opacity: 0;
    }
    
    @keyframes slideIn {
        from { transform: translateX(100%); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
    
    .card-title {
        font-size: 0.9rem;
        color: #94A3B8;
        text-transform: uppercase;
        letter-spacing: 1px;
        margin-bottom: 5px;
    }
    .card-value {
        font-size: 2.5rem;
        font-weight: bold;
    }
    .time-val { color: #38BDF8; }
    .dist-val { color: #A78BFA; }
    .alt-val { color: #F59E0B; }
    
    .traffic-indicator {
        display: flex;
        align-items: center;
        gap: 10px;
        margin-top: 10px;
        font-size: 0.9rem;
    }
    .dot {
        width: 12px;
        height: 12px;
        border-radius: 50%;
        box-shadow: 0 0 10px currentColor;
    }
    .dot.smooth { color: #10B981; background-color: #10B981; }
    .dot.moderate { color: #F59E0B; background-color: #F59E0B; }
    .dot.heavy { color: #EF4444; background-color: #EF4444; }

    iframe {
        border: none !important;
        margin: 0 !important;
        padding: 0 !important;
        pointer-events: auto !important;
        z-index: 1;
    }

    [data-testid="stSidebar"] {
        z-index: 100000 !important;
        pointer-events: auto !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_app_data():
    model = load_or_train_model()
    G = get_karachi_graph()
    return model, G

if 'model' not in st.session_state:
    with st.spinner("🌍 Loading Karachi Road Network..."):
        model, G = load_app_data()
        st.session_state.model = model
        st.session_state.G = G
else:
    model = st.session_state.model
    G = st.session_state.G

if 'start_coords' not in st.session_state: st.session_state.start_coords = None
if 'end_coords' not in st.session_state: st.session_state.end_coords = None
if 'last_click' not in st.session_state: st.session_state.last_click = None

LOCATIONS = {
    "Custom (Map Click)": None,
    "Saddar (Center)": (24.8596, 67.0084),
    "Clifton (South)": (24.8197, 67.0267),
    "DHA Phase 8": (24.7936, 67.0526),
    "Tariq Road (East)": (24.8743, 67.0604),
    "Gulshan-e-Iqbal": (24.9180, 67.0971),
    "Nazimabad": (24.9130, 67.0344),
    "Malir Cantt": (24.9398, 67.1856),
    "Kemari Port": (24.8191, 66.9774)
}

with st.sidebar:
    st.markdown("<h1 style='color:white; margin-bottom:0;'>🧭 Karachi Smart Route</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#38BDF8; font-size:1rem; margin-top:0; font-weight:bold;'>Best-in-Class A* Routing</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    if 'prev_start_loc' not in st.session_state:
        st.session_state.prev_start_loc = "Custom (Map Click)"
    if 'prev_end_loc' not in st.session_state:
        st.session_state.prev_end_loc = "Custom (Map Click)"
        
    start_loc_name = st.selectbox("🟢 Start Location", list(LOCATIONS.keys()), index=0)
    end_loc_name = st.selectbox("🔴 Destination", list(LOCATIONS.keys()), index=0)
    
    if start_loc_name != st.session_state.prev_start_loc:
        st.session_state.prev_start_loc = start_loc_name
        if start_loc_name != "Custom (Map Click)":
            st.session_state.start_coords = LOCATIONS[start_loc_name]
            
    if end_loc_name != st.session_state.prev_end_loc:
        st.session_state.prev_end_loc = end_loc_name
        if end_loc_name != "Custom (Map Click)":
            st.session_state.end_coords = LOCATIONS[end_loc_name]

    st.markdown("---")
    selected_hour = st.slider("🕒 Departure Time", 0, 23, datetime.datetime.now().hour, format="%d:00")
    
    st.markdown("---")
    show_alternative = st.checkbox("🔍 Compare with Dijkstra", value=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🗑️ Reset Points"):
            st.session_state.start_coords = None
            st.session_state.end_coords = None
            st.session_state.last_click = None
            st.rerun()
    
    st.markdown("<br>", unsafe_allow_html=True)
    if st.button("🔄 Force Refresh Map Data", help="Re-downloads the Karachi road network with latest settings."):
        if os.path.exists("data/karachi_graph.pkl"):
            os.remove("data/karachi_graph.pkl")
        st.cache_resource.clear()
        st.rerun()
    with col_b:
        find_route_btn = st.button("✨ FIND ROUTE")

    # Quick ML predictor in sidebar (works even if map overlays block main controls)
    st.markdown("---")
    st.markdown("<strong style='color:#94A3B8;'>Quick Traffic Predictor</strong>", unsafe_allow_html=True)
    ml_hour_sidebar = st.slider("Hour", 0, 23, datetime.datetime.now().hour, key='ml_hour_sidebar')
    days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    ml_day_sidebar = st.selectbox("Day", range(7), format_func=lambda x: days[x], index=4, key='ml_day_sidebar')
    weather_options = ['Clear', 'Clouds', 'Rain', 'Snow']
    ml_weather_sidebar = st.selectbox("Weather", weather_options, index=0, key='ml_weather_sidebar')
    if st.button("🧠 Predict (Sidebar)"):
        from traffic_model import predict_traffic_batch
        try:
            pred = float(predict_traffic_batch(model, [ml_hour_sidebar], [ml_day_sidebar], [ml_weather_sidebar])[0])
        except Exception as e:
            st.sidebar.error(f"Prediction error: {e}")
            pred = None

        if pred is not None:
            status = 'Smooth'
            color = '#10B981'
            if pred > 1.4:
                status = 'Heavy Traffic'
                color = '#EF4444'
            elif pred > 1.2:
                status = 'Moderate Traffic'
                color = '#F59E0B'

            st.session_state['last_ml_prediction'] = {
                'multiplier': pred,
                'status': status,
                'color': color,
                'hour': ml_hour_sidebar,
                'day': ml_day_sidebar,
                'weather': ml_weather_sidebar
            }
            st.sidebar.success(f"Predicted: {pred:.2f}x — {status}")

tab1, tab2 = st.tabs(["🧭 Route Planning (Task 1)", "📊 Traffic ML Prediction (Task 2)"])

with tab1:
    path, alt_path = None, None
    explored_nodes = None
    total_time, total_dist = 0, 0
    alt_time, alt_dist = 0, 0

    if find_route_btn:
        if not st.session_state.start_coords or not st.session_state.end_coords:
            st.sidebar.error("⚠️ Please select Start and Destination.")
        else:
            metric_weight = 'length' # Perfect fit for A* Shortest Distance
            with st.spinner("Calculating optimal routes..."):
                # We skip neural updates to keep it Pure A* as requested
                
                start_node = get_nearest_node(G, st.session_state.start_coords)
                end_node = get_nearest_node(G, st.session_state.end_coords)
                
                # Pure A* calculation
                path, total_time, total_dist = astar_path(G, start_node, end_node, weight=metric_weight)
                
                # Comparison route using Dijkstra
                if show_alternative and path:
                    alt_path, alt_time, alt_dist = get_alternative_path(G, start_node, end_node, path, weight=metric_weight)

    m = create_folium_map(
        G, 
        path=path, 
        start_coords=st.session_state.start_coords, 
        end_coords=st.session_state.end_coords, 
        alt_path=alt_path,
        explored_nodes=explored_nodes
    )

    if path:
        time_mins = int(total_time / 60)
        dist_km = round(total_dist / 1000, 2)
        
        overall_traffic = "Smooth"
        dot_class = "smooth"
        avg_speed = (dist_km / (time_mins / 60)) if time_mins > 0 else 0
        if avg_speed < 20:
            overall_traffic = "Heavy"
            dot_class = "heavy"
        elif avg_speed < 40:
            overall_traffic = "Moderate"
            dot_class = "moderate"

        cards_html = f"""<div class="floating-cards-container">
        <div class="glass-card" style="animation-delay: 0s;">
            <div class="card-title">Best Path (A*)</div>
            <div class="card-value dist-val">{dist_km} <span style="font-size:1.2rem; color:#94A3B8;">km</span></div>
            <div style="margin-top:10px; font-size:0.9rem; color:#10B981;">Optimal A* Solution</div>
        </div>"""
        
        if alt_path:
            alt_dist_km = round(alt_dist / 1000, 2)
            cards_html += f"""
        <div class="glass-card" style="animation-delay: 0.15s;">
            <div class="card-title">Comparison Path</div>
            <div class="card-value alt-val">{alt_dist_km} <span style="font-size:1.2rem; color:#94A3B8;">km</span></div>
            <div style="margin-top:10px; font-size:0.9rem; color:#A78BFA;">Via Dijkstra Algorithm</div>
        </div>"""
            
        cards_html += "\n</div>"
        st.markdown(cards_html, unsafe_allow_html=True)

    st_data = st_folium(m, width="100%", height=1000, returned_objects=["last_clicked"])

    if st_data and st_data.get("last_clicked"):
        lat = st_data["last_clicked"]["lat"]
        lon = st_data["last_clicked"]["lng"]
        clicked_coord = (lat, lon)
        
        if st.session_state.last_click != clicked_coord:
            st.session_state.last_click = clicked_coord
            if st.session_state.start_coords is None:
                st.session_state.start_coords = clicked_coord
                st.rerun()
            elif st.session_state.end_coords is None:
                st.session_state.end_coords = clicked_coord
                st.rerun()
            else:
                st.session_state.start_coords = clicked_coord
                st.session_state.end_coords = None
                st.rerun()

with tab2:
    st.markdown("<h2 style='color: white;'>🚦 Machine Learning Traffic Predictor</h2>", unsafe_allow_html=True)
    st.markdown("<p style='color: #94A3B8;'>Predict traffic congestion multipliers based on temporal and environmental features.</p>", unsafe_allow_html=True)
    
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        ml_hour = st.slider("Time of Day (Hour)", 0, 23, 17, help="0 = Midnight, 23 = 11 PM")
        
    with col2:
        days = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
        ml_day = st.selectbox("Day of Week", range(7), format_func=lambda x: days[x], index=4)
        
    with col3:
        weather_options = ['Clear', 'Clouds', 'Rain', 'Snow']
        ml_weather = st.selectbox("Weather Condition", weather_options, index=2)
        
    st.markdown("<br>", unsafe_allow_html=True)
    
    if st.button("🧠 Predict Traffic Density", use_container_width=True):
        with st.spinner("Analyzing data through Random Forest..."):
            from traffic_model import predict_traffic_batch
            
            # Create a mock batch of 1
            predicted_multiplier = predict_traffic_batch(
                model, 
                [ml_hour], 
                [ml_day], 
                [ml_weather]
            )[0]
            
            st.markdown("<br>", unsafe_allow_html=True)
            
            # Fancy metric display
            c1, c2, c3 = st.columns([1, 2, 1])
            with c2:
                # Determine traffic status based on multiplier
                # thresholds chosen for clearer UX; adjust via Task 2 metrics if needed
                status = "Smooth"
                color = "#10B981"
                if predicted_multiplier > 1.4:
                    status = "Heavy Traffic"
                    color = "#EF4444"
                elif predicted_multiplier > 1.2:
                    status = "Moderate Traffic"
                    color = "#F59E0B"
                    
                st.markdown(f"""
                <div style="background: rgba(15, 23, 42, 0.8); border: 1px solid rgba(255,255,255,0.1); border-radius: 16px; padding: 30px; text-align: center; box-shadow: 0 10px 30px rgba(0,0,0,0.5);">
                    <h3 style="color: #94A3B8; margin-top: 0;">Predicted Multiplier</h3>
                    <h1 style="font-size: 4rem; color: {color}; margin: 10px 0;">{predicted_multiplier:.2f}x</h1>
                    <h4 style="color: white; margin-bottom: 0;">{status}</h4>
                </div>
                """, unsafe_allow_html=True)
                
            st.markdown("<br>", unsafe_allow_html=True)
            st.info("💡 **How it works:** This multiplier scales base travel time in A*. A multiplier of 1.5x means 50% longer traversal time.")

    # Show model metrics if available
    info = get_model_info()
    if info:
        st.markdown("---")
        st.markdown(f"**Model:** {info.get('model_name', 'N/A')}  \n**Test MAE:** {info.get('test_mae', 0):.3f}  \n**Test R2:** {info.get('test_r2', 0):.3f}")

    # If a sidebar prediction was made, show it here as well
    if 'last_ml_prediction' in st.session_state:
        p = st.session_state['last_ml_prediction']
        st.markdown("<br>", unsafe_allow_html=True)
        c1, c2, c3 = st.columns([1, 2, 1])
        with c2:
            st.markdown(f"""
            <div style="background: rgba(15, 23, 42, 0.8); border: 1px solid rgba(255,255,255,0.1); border-radius: 16px; padding: 30px; text-align: center; box-shadow: 0 10px 30px rgba(0,0,0,0.5);">
                <h3 style="color: #94A3B8; margin-top: 0;">Sidebar Predicted Multiplier</h3>
                <h1 style="font-size: 4rem; color: {p['color']}; margin: 10px 0;">{p['multiplier']:.2f}x</h1>
                <h4 style="color: white; margin-bottom: 0;">{p['status']}</h4>
                <div style="color:#94A3B8; margin-top:8px;">{p['hour']}:00 — {['Mon','Tue','Wed','Thu','Fri','Sat','Sun'][p['day']]} — {p['weather']}</div>
            </div>
            """, unsafe_allow_html=True)

