
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path

# ---------------- PAGE SETTINGS ----------------

st.set_page_config(
    page_title="SmartFlow AI",
    page_icon="🚦",
    layout="wide"
)

BASE = Path(__file__).parent
MODEL_PATH = BASE / "Models" / "smartflow_model.pkl"
DATA_PATH = BASE / "Data" / "prepared_traffic.csv"

INITIAL = {
    "Road A": 10,
    "Road B": 25,
    "Road C": 12,
    "Road D": 5
}

ROADS = list(INITIAL.keys())
MIN_GREEN = 15
MAX_GREEN = 60
CLEARANCE = 3

# ---------------- LOAD TRAINED MODEL ----------------

@st.cache_resource
def load_model():
    if MODEL_PATH.exists():
        return joblib.load(MODEL_PATH)
    return None

try:
    model = load_model()
    model_error = None
except Exception as e:
    model = None
    model_error = str(e)

# ---------------- SESSION DATA ----------------

if "traffic" not in st.session_state:
    st.session_state.traffic = INITIAL.copy()

if "waiting" not in st.session_state:
    st.session_state.waiting = {r: 0 for r in ROADS}

if "cycle" not in st.session_state:
    st.session_state.cycle = 1

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "history" not in st.session_state:
    st.session_state.history = []

for road, count in INITIAL.items():
    key = "queue_" + road
    if key not in st.session_state:
        st.session_state[key] = count

# ---------------- HELPER FUNCTIONS ----------------

def congestion(cars):
    if cars <= 10:
        return "Low", "🟢"
    elif cars <= 25:
        return "Moderate", "🟡"
    return "High", "🔴"


def green_duration(cars):
    return min(MAX_GREEN, max(MIN_GREEN, cars * 2))


def choose_signal(traffic, waiting, mode="Adaptive"):

    if mode == "Fixed-Time":
        road = ROADS[(st.session_state.cycle - 1) % 4]

    else:
        road = max(
            ROADS,
            key=lambda r: traffic[r] + waiting[r] * 0.5
        )

    seconds = min(
        MAX_GREEN,
        max(MIN_GREEN, traffic[road] * 2)
    )

    return road, seconds



def reset():
    st.session_state.traffic = INITIAL.copy()
    st.session_state.waiting = {r: 0 for r in ROADS}
    st.session_state.cycle = 1
    st.session_state.last_result = None
    st.session_state.history = []

    for road, count in INITIAL.items():
        st.session_state["queue_" + road] = count


# ---------------- ML PREDICTION ----------------

def predict_traffic():
    if model is None:
        raise ValueError(
            "Trained model not found. Check Models/smartflow_model.pkl."
        )

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            "prepared_traffic.csv was not found in the Data folder."
        )

    df = pd.read_csv(DATA_PATH)

    required = {"time", "activity", "hour", "day"}

    if not required.issubset(df.columns):
        raise ValueError(
            "CSV must contain time, activity, hour and day."
        )

    df["time"] = pd.to_datetime(df["time"], errors="coerce")

    df = df.dropna(
        subset=["time", "activity", "hour", "day"]
    ).sort_values("time")

    if len(df) < 2:
        raise ValueError("At least two valid records are required.")

    previous = df.iloc[-2]
    current = df.iloc[-1]

    values = {
        "hour": current["hour"],
        "day": current["day"],
        "previous_activity": previous["activity"],
        "activity": current["activity"]
    }

    features = getattr(
        model, "feature_names_in_", None
    )

    if features is None:
        features = [
            "hour", "day", "previous_activity", "activity"
        ]

    missing = [f for f in features if f not in values]

    if missing:
        raise ValueError(
            "Model feature mismatch: " + ", ".join(missing)
        )

    X = pd.DataFrame(
        [[values[f] for f in features]],
        columns=list(features)
    )

    return float(model.predict(X)[0])


# ---------------- RUN ONE TRAFFIC CYCLE ----------------


def run_cycle():

    traffic = {
        road: int(st.session_state["queue_" + road])
        for road in ROADS
    }

    waiting = st.session_state.waiting

    mode = st.session_state.get(
        "control_mode", "Adaptive"
    )

    road, seconds = choose_signal(
        traffic, waiting, mode
    )

    # Other roads continue waiting
    for r in ROADS:
        if r != road and traffic[r] > 0:
            waiting[r] += seconds + CLEARANCE

    # Simulate vehicles passing
    passed = min(traffic[road], seconds // 2)

    traffic[road] -= passed
    waiting[road] = 0

    st.session_state.traffic = traffic
    st.session_state["queue_" + road] = traffic[road]

    st.session_state.cycle += 1

    st.session_state.last_result = {
        "road": road,
        "passed": passed,
        "remaining": traffic[road],
        "seconds": seconds,
        "mode": mode
    }

    st.session_state.history.append({
        "Cycle": st.session_state.cycle - 1,
        "Mode": mode,
        "Road": road,
        "Vehicles Passed": passed,
        "Vehicles Remaining": traffic[road],
        "Green Time": seconds
    })


# ---------------- FIXED VS ADAPTIVE EXPERIMENT ----------------

def simulate(strategy, arrivals, steps=60):
    queues = {r: 0 for r in ROADS}
    waits = {r: 0 for r in ROADS}

    completed_waits = []
    queue_total = 0
    completed = 0
    clearance_left = 0
    current_road = None
    green_left = 0

    for step in range(steps):

        # Same vehicle arrivals for both strategies.
        for i, road in enumerate(ROADS):
            queues[road] += int(arrivals[step][i])

        # Waiting time increases for queued vehicles.
        for road in ROADS:
            waits[road] += queues[road]

        queue_total += sum(queues.values())

        # Simulate a clearance interval when changing roads.
        if clearance_left > 0:
            clearance_left -= 1
            continue

        if green_left <= 0:

            if current_road is not None:
                clearance_left = CLEARANCE - 1

            if strategy == "Fixed-Time":
                current_road = ROADS[(step // 6) % 4]
                green_left = 6
            else:
                current_road = max(
                    ROADS,
                    key=lambda r: queues[r] + waits[r] * 0.05
                )
                green_left = min(
                    8, max(3, queues[current_road] // 2 + 3)
                )

        # One approach receives green at a time.
        road = current_road
        served = min(queues[road], 8)

        if served > 0:
            average_wait = waits[road] / queues[road]
            completed_waits.extend([average_wait] * served)
            queues[road] -= served
            waits[road] = max(0, waits[road] - int(average_wait * served))

        completed += served
        green_left -= 1

    average_wait = (
        sum(completed_waits) / len(completed_waits)
        if completed_waits else 0
    )

    average_queue = queue_total / steps

    return {
        "Average Waiting Time": round(average_wait, 2),
        "Average Queue Length": round(average_queue, 2),
        "Completed Vehicles": completed
    }


# ---------------- CUSTOM DASHBOARD DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background: #0b1220;
    color: #e8eef8;
}
.block-container {
    max-width: 1450px;
    padding-top: 1.5rem;
}
h1, h2, h3 {
    color: #f3f6fc;
}
[data-testid="stMetric"] {
    background: #172438;
    border: 1px solid #34465e;
    padding: 13px;
    border-radius: 10px;
}
.road {
    background: #172438;
    border: 1px solid #34465e;
    border-radius: 12px;
    padding: 16px;
    text-align: center;
    min-height: 145px;
}
.active {
    background: #10382f;
    border: 2px solid #20c887;
}
.roadname {
    font-size: 18px;
    font-weight: bold;
}
.count {
    font-size: 27px;
    font-weight: bold;
    margin: 8px;
}
.center {
    background: #263449;
    border: 1px dashed #7d91ad;
    border-radius: 10px;
    padding: 20px;
    text-align: center;
    font-weight: bold;
    margin: 12px 0;
}
</style>
""", unsafe_allow_html=True)


# ---------------- DASHBOARD HEADER ----------------

st.title("🚦 SmartFlow AI")
st.subheader("Intelligent Adaptive Traffic Signal Management")
st.caption("AI-powered traffic prediction and signal simulation")

st.divider()



# ---------------- SIDEBAR CONTROLS ----------------

with st.sidebar:
    st.header("🎛️ Control Panel")

    mode = st.selectbox(
        "Signal Control Mode",
        ["Adaptive", "Fixed-Time"],
        key="control_mode"
    )

    st.caption("Adjust traffic conditions.")

    for road in ROADS:
        st.session_state.traffic[road] = st.slider(
            road,
            0,
            100,
            key="queue_" + road
        )

    st.divider()

    st.button(
        "▶ Run Traffic Cycle",
        type="primary",
        use_container_width=True,
        on_click=run_cycle
    )

    st.button(
        "↻ Reset Simulation",
        use_container_width=True,
        on_click=reset
    )

# ---------------- TRAFFIC OVERVIEW ----------------

traffic = st.session_state.traffic
waiting = st.session_state.waiting

mode = st.session_state.get(
    "control_mode", "Adaptive"
)

selected_road, green_time = choose_signal(
    traffic, waiting, mode
)

total = sum(traffic.values())

st.subheader("📊 Traffic Overview")

a, b, c, d = st.columns(4)

a.metric("Vehicles Waiting", total)
b.metric("Active Roads", 4)
c.metric("Next Green Signal", selected_road)
d.metric("Simulation Cycle", st.session_state.cycle)

st.divider()

# ---------------- INTERSECTION DISPLAY ----------------

st.subheader("🚗 Live Intersection Monitoring")
st.caption("Green indicates the next selected approach.")

def show_road(name):
    cars = traffic[name]
    status, emoji = congestion(cars)

    active = name == selected_road
    css = "road active" if active else "road"

    signal = "🟢 GREEN" if active else "🔴 RED"

    st.markdown(
        f"""
        <div class="{css}">
            <div class="roadname">{name}</div>
            <div class="count">{cars} 🚘</div>
            <div>{emoji} {status} Congestion</div>
            <div style="margin-top:10px;font-weight:bold">
                {signal}
            </div>
            <div style="font-size:12px">
                Waiting: {waiting[name]} units
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )

left, middle, right = st.columns([1, 1.2, 1])

with left:
    st.markdown("<div style='height:65px'></div>", unsafe_allow_html=True)
    show_road("Road D")

with middle:
    show_road("Road A")
    st.markdown(
        '<div class="center">SMARTFLOW AI<br>FOUR-ROAD INTERSECTION</div>',
        unsafe_allow_html=True
    )
    show_road("Road C")

with right:
    st.markdown("<div style='height:65px'></div>", unsafe_allow_html=True)
    show_road("Road B")

st.divider()

# ---------------- ADAPTIVE DECISION ----------------

st.subheader("🧠 Adaptive Signal Decision")

x, y = st.columns(2)

with x:
    st.success(f"Selected Road: {selected_road}")
    st.metric("Green Duration", f"{green_time} seconds")

    st.info(f"Control Mode: {st.session_state.control_mode}")
with y:
    st.write("**Vehicle Distribution**")
    chart_df = pd.DataFrame({
        "Vehicles": traffic
    })
    st.bar_chart(chart_df, height=250)

st.divider()

# ---------------- ML FORECAST ----------------

st.subheader("🤖 AI Traffic Forecast")

forecast, details = st.columns([1, 2])

with forecast:
    try:
        prediction = predict_traffic()

        st.metric(
            "Predicted Traffic Activity",
            f"{prediction:.2f}"
        )

        st.success("Trained Random Forest model is working.")

    except Exception as e:
        st.warning(f"Forecast unavailable: {e}")

with details:
    st.write(
        "The trained Random Forest model uses historical traffic "
        "records from prepared_traffic.csv to predict traffic activity."
    )
    st.caption(
        "Prediction is displayed in the original target units. "
        "It is not treated as a live vehicle count."
    )

    if model_error:
        st.caption("Model loading detail: " + model_error)

st.divider()

# ---------------- MODEL EVALUATION ----------------

st.subheader("📈 Model Evaluation")

if DATA_PATH.exists():
    try:
        evaluation_df = pd.read_csv(DATA_PATH)

        if (
            model is not None
            and "next_activity" in evaluation_df.columns
        ):
            evaluation_df["time"] = pd.to_datetime(
                evaluation_df["time"], errors="coerce"
            )
            evaluation_df = evaluation_df.sort_values("time")

            evaluation_df["previous_activity"] = (
                evaluation_df["activity"].shift(1)
            )

            features = list(
                getattr(
                    model,
                    "feature_names_in_",
                    ["hour", "day", "previous_activity", "activity"]
                )
            )

            valid = evaluation_df.dropna(
                subset=features + ["next_activity"]
            )

            if len(valid) >= 2:
                # Use the final portion as a chronological test set.
                test = valid.iloc[max(1, int(len(valid) * 0.8)):]

                if len(test) > 0:
                    actual = test["next_activity"].astype(float)
                    predicted = model.predict(test[features])

                    mae = np.mean(np.abs(actual - predicted))
                    rmse = np.sqrt(
                        np.mean((actual - predicted) ** 2)
                    )

                    e1, e2 = st.columns(2)
                    e1.metric("MAE", f"{mae:.3f}")
                    e2.metric("RMSE", f"{rmse:.3f}")

                    st.caption(
                        "Evaluation uses the next_activity target column "
                        "and a chronological test portion."
                    )
                else:
                    st.info("Not enough held-out records for evaluation.")
            else:
                st.info("Not enough valid labelled records.")
        else:
            st.info(
                "For MAE and RMSE here, the CSV must contain a "
                "next_activity column with actual future labels. "
                "Otherwise, use the held-out evaluation results "
                "from your Colab training notebook."
            )

    except Exception as e:
        st.warning(f"Evaluation unavailable: {e}")
else:
    st.info("Traffic dataset is not available.")

st.divider()

# ---------------- FIXED VS ADAPTIVE COMPARISON ----------------

st.subheader("⚖️ Fixed-Time vs Adaptive Comparison")

st.write(
    "Both strategies are tested using the same generated traffic "
    "arrivals for a fair simulation comparison."
)

if st.button("Run Performance Comparison", type="primary"):

    rng = np.random.default_rng(42)

    # Traffic arrival rates for four simulated roads.
    rates = [3, 5, 2, 4]

    arrivals = rng.poisson(
        lam=rates,
        size=(60, 4)
    )

    fixed = simulate("Fixed-Time", arrivals)
    adaptive = simulate("Adaptive", arrivals)

    comparison = pd.DataFrame(
        [fixed, adaptive],
        index=["Fixed-Time", "Adaptive"]
    )

    st.session_state.comparison = comparison

if "comparison" in st.session_state:

    comparison = st.session_state.comparison

    st.dataframe(
        comparison,
        use_container_width=True
    )

    st.write("**Average Waiting Time Comparison**")

    st.bar_chart(
        comparison[["Average Waiting Time"]]
    )

    st.write("**Average Queue Length Comparison**")

    st.bar_chart(
        comparison[["Average Queue Length"]]
    )

    st.write("**Completed Vehicles Comparison**")

    st.bar_chart(
        comparison[["Completed Vehicles"]]
    )

    st.download_button(
        "⬇ Download Comparison Results",
        data=comparison.to_csv().encode("utf-8"),
        file_name="smartflow_comparison.csv",
        mime="text/csv"
    )

st.divider()



# ---------------- LATEST CYCLE RESULT ----------------

st.subheader("📋 Latest Simulation Result")

if st.session_state.last_result:

    result = st.session_state.last_result

    p, q, r, s = st.columns(4)

    p.metric("Control Mode", result["mode"])
    q.metric("Road Served", result["road"])
    r.metric("Vehicles Passed", result["passed"])
    s.metric(
        "Green Duration",
        f'{result["seconds"]} sec'
    )

    st.success(
        f'{result["passed"]} vehicles passed through '
        f'{result["road"]}.'
    )

else:
    st.caption("Run a traffic cycle to display results.")

# ---------------- CYCLE HISTORY ----------------

if st.session_state.history:

    st.subheader("📊 Traffic Cycle History")

    history_df = pd.DataFrame(st.session_state.history)

    st.dataframe(history_df, use_container_width=True)

    st.download_button(
        "⬇ Export Traffic History",
        data=history_df.to_csv(index=False).encode("utf-8"),
        file_name="smartflow_traffic_history.csv",
        mime="text/csv"
    )

st.divider()

st.caption(
    "SmartFlow AI | Educational Traffic Simulation | "
    "Not connected to real traffic signals."
)
