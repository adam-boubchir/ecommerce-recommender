
from pathlib import Path

import pandas as pd
import streamlit as st

from serving.redis.client import get_redis_client
from serving.recommendation_service import get_recommendations


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

USERS_FILE = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "users_with_recommendations.csv"
)

REDIS_KEY = "ecommerce:recommendations:v2"


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="E-commerce Recommender",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# 3. CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
        .main-title {
            font-size: 34px;
            font-weight: 700;
            margin-bottom: 5px;
        }

        .subtitle {
            color: #888888;
            font-size: 16px;
            margin-bottom: 25px;
        }

        div[data-testid="stMetric"] {
            background-color: rgba(128, 128, 128, 0.08);
            padding: 15px;
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# 4. LOAD ALL USER IDS
# ============================================================

@st.cache_data
def load_users():

    if not USERS_FILE.exists():
        raise FileNotFoundError(
            f"Users file not found: {USERS_FILE}"
        )

    df = pd.read_csv(
        USERS_FILE,
        dtype={"user_id": "string"}
    )

    if "user_id" not in df.columns:
        raise ValueError(
            "The CSV file must contain a user_id column."
        )

    users = (
        df["user_id"]
        .dropna()
        .str.strip()
    )

    users = users[
        users.str.fullmatch(r"\d+").fillna(False)
    ]

    users = sorted(
        users.drop_duplicates().tolist(),
        key=int
    )

    return users


# ============================================================
# 5. REDIS CONNECTION
# ============================================================

@st.cache_resource
def get_redis_connection():

    client = get_redis_client()

    client.ping()

    return client


# ============================================================
# 6. HEADER
# ============================================================

st.markdown(
    '<div class="main-title">'
    '🛍️ E-commerce Recommender'
    '</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="subtitle">'
    'Intelligent Personalized Recommendation Platform '
    'powered by ALS, Apache Spark and Redis.'
    '</div>',
    unsafe_allow_html=True,
)

st.divider()


# ============================================================
# 7. LOAD DATA AND CONNECT
# ============================================================

try:

    users = load_users()
    redis_client = get_redis_connection()

    users_set = set(users)

except Exception as e:

    st.error(f"Initialization error: {e}")
    st.stop()


# ============================================================
# 8. DASHBOARD STATISTICS
# ============================================================

try:

    total_users_csv = len(users)

    total_users_redis = redis_client.hlen(REDIS_KEY)

    redis_memory = redis_client.info("memory")

    memory_mb = (
        redis_memory.get("used_memory", 0)
        / (1024 ** 2)
    )

    total_recommendations = 0

    for _, raw_recommendations in redis_client.hscan_iter(
        REDIS_KEY,
        count=5000
    ):
        import json
        total_recommendations += len(
            json.loads(raw_recommendations)
        )

except Exception as e:

    st.error(f"Redis statistics error: {e}")
    st.stop()


st.subheader("📊 Dashboard Overview")

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric(
        "Users with recommendations",
        f"{total_users_csv:,}"
    )

with col2:
    st.metric(
        "Redis stored users",
        f"{total_users_redis:,}"
    )

with col3:
    st.metric(
        "Total recommendations",
        f"{total_recommendations:,}"
    )

with col4:
    st.metric(
        "Redis memory usage",
        f"{memory_mb:.2f} MB"
    )


st.divider()


# ============================================================
# 9. USER SELECTION
# ============================================================

st.subheader("👤 User Selection")

st.caption(
    f"Search among {total_users_csv:,} available users."
)

selection_method = st.radio(
    "Choose your selection method:",
    [
        "Search for a user",
        "Enter User ID manually"
    ],
    horizontal=True,
)

selected_user = None


if selection_method == "Search for a user":

    selected_user = st.selectbox(
        "Search and select a User ID",
        options=users,
        index=None,
        placeholder="Type a User ID to search...",
        help="All users with recommendations in Redis are available."
    )

else:

    manual_user = st.text_input(
        "Enter User ID",
        placeholder="Example: 838436"
    ).strip()

    if manual_user:

        if not manual_user.isdigit():

            st.warning(
                "Please enter a valid numeric User ID."
            )

        elif manual_user not in users_set:

            st.warning(
                "This User ID does not exist in the "
                "list of users with recommendations."
            )

        else:

            selected_user = manual_user


# ============================================================
# 10. GET AND DISPLAY RECOMMENDATIONS
# ============================================================

if selected_user is not None:

    st.divider()

    st.subheader("🎯 Personalized Recommendations")

    st.info(
        f"Selected User ID: {selected_user}"
    )

    try:

        recommendations = get_recommendations(
            user_id=int(selected_user),
            limit=10
        )

        if not recommendations:

            st.warning(
                "No recommendations found for this user."
            )

        else:

            st.success(
                f"{len(recommendations)} recommendations found!"
            )

            recommendations_df = pd.DataFrame(
                recommendations
            )

            recommendations_df = recommendations_df.rename(
                columns={
                    "rank": "Rank",
                    "item_id": "Product ID",
                    "score": "Recommendation Score",
                    "predicted_score": "Recommendation Score"
                }
            )

            display_columns = [
                "Rank",
                "Product ID",
                "Recommendation Score"
            ]

            display_columns = [
                col for col in display_columns
                if col in recommendations_df.columns
            ]

            recommendations_df = recommendations_df[
                display_columns
            ]

            if "Recommendation Score" in recommendations_df.columns:

                recommendations_df[
                    "Recommendation Score"
                ] = recommendations_df[
                    "Recommendation Score"
                ].round(8)

            st.dataframe(
                recommendations_df,
                use_container_width=True,
                hide_index=True
            )

            csv_data = recommendations_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="⬇️ Download recommendations",
                data=csv_data,
                file_name=(
                    f"recommendations_user_{selected_user}.csv"
                ),
                mime="text/csv"
            )

    except Exception as e:

        st.error(
            f"Error retrieving recommendations: {e}"
        )


# ============================================================
# 11. SIDEBAR
# ============================================================

with st.sidebar:

    st.title("🛍️ E-commerce Recommender")

    st.caption("Personalized Recommendation System")

    st.divider()

    st.subheader("Architecture")

    st.markdown(
        """
        **Data**
        - RetailRocket

        **Processing**
        - Apache Spark

        **Machine Learning**
        - ALS (Spark MLlib)

        **Serving**
        - Redis

        **Frontend**
        - Streamlit
        """
    )

    st.divider()

    st.subheader("System Status")

    st.success("Redis connected")
    st.success("Users dataset loaded")

    st.caption(
        f"Available users: {total_users_csv:,}"
    )

    st.caption(
        f"Redis users: {total_users_redis:,}"
    )

    st.divider()

    if st.button(
        "🔄 Refresh users list",
        use_container_width=True
    ):

        load_users.clear()
        st.rerun()

    st.caption(
        "E-commerce Recommender | Big Data & AI"
    )
