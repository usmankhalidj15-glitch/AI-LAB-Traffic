import streamlit as st
import folium
from streamlit_folium import st_folium
from map_utils import get_karachi_graph, get_nearest_node, create_folium_map
from traffic_model import load_or_train_model
from astar import update_graph_traffic, astar_path, get_alternative_path
import datetime

st.set_page_config(page_title="Karachi Smart Router", page_icon="🧭", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .block-container {
        padding: 0rem !important;
        max-width: 100% !important;
        overflow: hidden;
    }
    header[data-testid="stHeader"] {
        display: none !important;
    }
    
    section[data-testid="stSidebar"] {
        background: rgba(15, 23, 42, 0.75) !important;
        backdrop-filter: blur(20px) !important;
        -webkit-backdrop-filter: blur(20px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.1) !important;
        box-shadow: 4px 0 24px rgba(0,0,0,0.5) !important;
    }
    
    section[data-testid="stSidebar"]::-webkit-scrollbar {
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
        pointer-events: none;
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
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource(show_spinner=False)
def load_app_data():
    model = load_or_train_model()
    G = get_karachi_graph()
    return model, G

if 'model' not in st.session_state:
    with st.spinner("🌍 Initializing Karachi Neural Traffic Core..."):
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
    st.markdown("<h1 style='color:white; margin-bottom:0;'>🧭 SmartRoute</h1>", unsafe_allow_html=True)
    st.markdown("<p style='color:#38BDF8; font-size:1rem; margin-top:0; font-weight:bold;'>AI Traffic Optimization</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    routing_mode = st.radio("🛣️ Routing Mode", ["Static (Task 1)", "AI-Dynamic (Task 2)"], index=1)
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
    show_alternative = st.checkbox("🔍 Analyze Alternative Routes", value=True)
    
    st.markdown("<br>", unsafe_allow_html=True)
    col_a, col_b = st.columns(2)
    with col_a:
        if st.button("🗑️ Reset"):
            st.session_state.start_coords = None
            st.session_state.end_coords = None
            st.session_state.last_click = None
            st.rerun()
    with col_b:
        find_route_btn = st.button("✨ FIND ROUTE")

path, alt_path = None, None
total_time, total_dist = 0, 0
alt_time, alt_dist = 0, 0

if find_route_btn:
    if not st.session_state.start_coords or not st.session_state.end_coords:
        st.sidebar.error("⚠️ Please select Start and Destination.")
    else:
        with st.spinner("Analyzing routes..."):
            if routing_mode == "AI-Dynamic (Task 2)":
                update_graph_traffic(G, model, selected_hour)
            else:
                for u, v, k, data in G.edges(keys=True, data=True):
                    data['traffic_level'] = 1.0
                    data['weight'] = data.get('travel_time', data.get('length', 10) / 10.0)
            
            start_node = get_nearest_node(G, st.session_state.start_coords)
            end_node = get_nearest_node(G, st.session_state.end_coords)
            
            path, total_time, total_dist = astar_path(G, start_node, end_node)
            
            if show_alternative and path:
                alt_path, alt_time, alt_dist = get_alternative_path(G, start_node, end_node, path)

m = create_folium_map(
    G, 
    path=path, 
    start_coords=st.session_state.start_coords, 
    end_coords=st.session_state.end_coords, 
    alt_path=alt_path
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
        <div class="card-title">Estimated Arrival</div>
        <div class="card-value time-val">{time_mins} <span style="font-size:1.2rem; color:#94A3B8;">min</span></div>
        <div class="traffic-indicator">
            <div class="dot {dot_class}"></div>
            <span style="color:#CBD5E1;">{overall_traffic} Conditions</span>
        </div>
    </div>
    <div class="glass-card" style="animation-delay: 0.15s;">
        <div class="card-title">Trip Distance</div>
        <div class="card-value dist-val">{dist_km} <span style="font-size:1.2rem; color:#94A3B8;">km</span></div>
        <div style="margin-top:10px; font-size:0.9rem; color:#CBD5E1;">Via primary routing algorithm</div>
    </div>"""
    
    if alt_path:
        alt_time_mins = int(alt_time / 60)
        time_diff = alt_time_mins - time_mins
        diff_str = f"+{time_diff}" if time_diff > 0 else str(time_diff)
        
        cards_html += f"""
    <div class="glass-card" style="animation-delay: 0.3s;">
        <div class="card-title">Alternative Route</div>
        <div class="card-value alt-val">{alt_time_mins} <span style="font-size:1.2rem; color:#94A3B8;">min</span></div>
        <div style="margin-top:10px; font-size:0.9rem; color:#CBD5E1;">{diff_str} min difference</div>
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
