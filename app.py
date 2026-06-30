
import streamlit as st
import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv
import numpy as np
import joblib
import matplotlib.pyplot as plt
import os

# ── Page Config ───────────────────────────────────────────────
st.set_page_config(
    page_title="GNN Social Media Influence Predictor",
    page_icon="📊",
    layout="wide"
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .main { background-color: #f5f7fa; }
    .block-container { padding: 2rem 3rem; }

    .header-box {
        background: linear-gradient(135deg, #1877F2, #0a4fa3);
        padding: 2.5rem;
        border-radius: 16px;
        text-align: center;
        margin-bottom: 2rem;
        box-shadow: 0 4px 20px rgba(24,119,242,0.3);
    }
    .header-box h1 {
        color: white;
        font-size: 1.9rem;
        margin: 0;
        font-weight: 800;
        line-height: 1.3;
    }
    .header-box p {
        color: #cce0ff;
        font-size: 1rem;
        margin-top: 0.6rem;
    }

    .metric-box {
        background: white;
        border-radius: 12px;
        padding: 1.5rem;
        text-align: center;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.07);
    }
    .metric-box h2 {
        color: #1877F2;
        font-size: 2rem;
        margin: 0;
        font-weight: 800;
    }
    .metric-box p {
        color: #666;
        margin: 0;
        font-size: 0.9rem;
    }

    .section-title {
        color: #1a1a2e;
        font-size: 1.2rem;
        font-weight: 700;
        margin: 1.5rem 0 1rem 0;
        padding-left: 0.7rem;
        border-left: 4px solid #1877F2;
    }

    .result-card {
        background: white;
        border-radius: 16px;
        padding: 2rem;
        border: 2px solid #1877F2;
        margin-top: 1rem;
        box-shadow: 0 4px 16px rgba(24,119,242,0.15);
    }

    .stat-card {
        background: white;
        border-radius: 12px;
        padding: 1.2rem;
        text-align: center;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.06);
    }
    .stat-card h2 {
        font-size: 1.8rem;
        margin: 0;
        font-weight: 800;
    }
    .stat-card p {
        color: #666;
        margin: 0;
        font-size: 0.85rem;
    }

    .influence-high   { color: #e53935; font-size: 1.5rem; font-weight: 800; }
    .influence-medium { color: #f57c00; font-size: 1.5rem; font-weight: 800; }
    .influence-low    { color: #2e7d32; font-size: 1.5rem; font-weight: 800; }

    /* Fix input form to light theme */
    div[data-baseweb="select"] > div {
        background-color: white !important;
        border: 1px solid #ddd !important;
        color: #333 !important;
    }
    div[data-testid="stNumberInput"] input {
        background-color: white !important;
        color: #333 !important;
    }
    div[data-baseweb="input"] {
        background-color: white !important;
    }
    label, p, .stMarkdown {
        color: #333 !important;
    }
    .stSlider > div { color: #333 !important; }

    div[data-testid="stButton"] > button {
        background: linear-gradient(135deg, #1877F2, #0a4fa3);
        color: white;
        border: none;
        padding: 0.75rem 3rem;
        border-radius: 10px;
        font-size: 1.1rem;
        font-weight: 700;
        width: 100%;
        margin-top: 1rem;
        cursor: pointer;
    }

    .footer {
        text-align: center;
        color: #999;
        font-size: 0.8rem;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #e0e0e0;
    }
</style>
""", unsafe_allow_html=True)

# ── Model ─────────────────────────────────────────────────────
class GNN(torch.nn.Module):
    def __init__(self, input_dim):
        super(GNN, self).__init__()
        self.conv1 = GCNConv(input_dim, 64)
        self.conv2 = GCNConv(64, 32)
        self.lin   = torch.nn.Linear(32, 1)

    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        x = F.dropout(x, p=0.3, training=self.training)
        x = F.relu(self.conv2(x, edge_index))
        return self.lin(x).squeeze()

@st.cache_resource
def load_model():
    m = GNN(input_dim=11)
    m.load_state_dict(torch.load('gcn_model.pth', map_location='cpu'))
    m.eval()
    return m

@st.cache_resource
def load_scalers():
    return joblib.load('scaler_X.pkl'), joblib.load('scaler_y.pkl')

model = load_model()
scaler_X, scaler_y = load_scalers()

content_types    = ['Video', 'Image', 'Text', 'Link']
categories       = ['Entertainment', 'News', 'Sports', 'Education', 'Politics']
sentiments       = ['Positive', 'Neutral', 'Negative']
influencer_tiers = ['Nano', 'Micro', 'Macro', 'Mega']

# ── Header ────────────────────────────────────────────────────
st.markdown("""
<div class="header-box">
    <h1>📊 Graph Neural Network Approach for<br>Social Media Post Influence Prediction</h1>
    <p>Predicting Social Media Post Influence Using GNN &nbsp;|&nbsp; Graduation Project 2026</p>
</div>
""", unsafe_allow_html=True)

# ── Stats Row ─────────────────────────────────────────────────
c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown('<div class="metric-box"><h2>0.7785</h2><p>GNN R² Score</p></div>', unsafe_allow_html=True)
with c2:
    st.markdown('<div class="metric-box"><h2>984</h2><p>Posts Analyzed</p></div>', unsafe_allow_html=True)
with c3:
    st.markdown('<div class="metric-box"><h2>11</h2><p>Features Used</p></div>', unsafe_allow_html=True)
with c4:
    st.markdown('<div class="metric-box"><h2>5.34</h2><p>Mean Abs Error</p></div>', unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# ── Input Form ────────────────────────────────────────────────
st.markdown('<div class="section-title">📝 Enter Post Details</div>', unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    content_type    = st.selectbox("Content Type",    content_types)
    category        = st.selectbox("Category",        categories)
    sentiment       = st.selectbox("Sentiment",       sentiments)
    influencer_tier = st.selectbox("Influencer Tier", influencer_tiers)

with col2:
    views          = st.number_input("Views",          min_value=0, value=10000)
    follower_count = st.number_input("Follower Count", min_value=0, value=50000)
    hashtag_count  = st.number_input("Hashtag Count",  min_value=0, value=5)
    content_length = st.number_input("Content Length", min_value=0, value=150)

with col3:
    hour_of_day = st.slider("Hour of Day", 0, 23, 12)
    has_media   = st.selectbox("Has Media?",   ["Yes", "No"])
    is_verified = st.selectbox("Is Verified?", ["Yes", "No"])

predict = st.button("🔮 Predict Influence")

# ── Prediction ────────────────────────────────────────────────
if predict:
    ct  = content_types.index(content_type)
    cat = categories.index(category)
    sen = sentiments.index(sentiment)
    it  = influencer_tiers.index(influencer_tier)
    hm  = 1 if has_media   == "Yes" else 0
    iv  = 1 if is_verified == "Yes" else 0

    raw    = np.array([[ct, cat, views, follower_count,
                        hour_of_day, hashtag_count,
                        content_length, sen, it, hm, iv]], dtype=np.float64)
    scaled = scaler_X.transform(raw)
    x_t    = torch.tensor(scaled, dtype=torch.float)
    ei     = torch.tensor([[0, 0], [0, 0]], dtype=torch.long)

    with torch.no_grad():
        pred_scaled = model(x_t, ei)
        pred_val = pred_scaled.item() if pred_scaled.dim() == 0 else pred_scaled[0].item()

    pred = float(scaler_y.inverse_transform([[pred_val]])[0][0])
    pred = max(0.1, pred)

    # Estimate interactions
    total_interactions = (pred / 100) * views
    est_likes    = int(total_interactions * 0.60)
    est_comments = int(total_interactions * 0.20)
    est_shares   = int(total_interactions * 0.20)

    if pred < 3:
        level, css = "🟢 Low Influence",    "influence-low"
    elif pred < 7:
        level, css = "🟡 Medium Influence", "influence-medium"
    else:
        level, css = "🔴 High Influence",   "influence-high"

    # Result card
    st.markdown('<div class="section-title">📈 Prediction Results</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="result-card">
        <div style="display:flex; justify-content:space-around; align-items:center; flex-wrap:wrap; gap:1rem;">
            <div style="text-align:center;">
                <p style="color:#666; margin:0; font-size:0.95rem;">Predicted Engagement Rate</p>
                <h1 style="color:#1877F2; font-size:3.5rem; margin:0; font-weight:900;">{pred:.2f}%</h1>
            </div>
            <div style="text-align:center;">
                <p style="color:#666; margin:0; font-size:0.95rem;">Influence Level</p>
                <p class="{css}">{level}</p>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Estimated interactions
    st.markdown('<div class="section-title">💬 Estimated Interactions</div>', unsafe_allow_html=True)
    i1, i2, i3, i4 = st.columns(4)
    with i1:
        st.markdown(f'<div class="stat-card"><h2 style="color:#e53935;">❤️ {est_likes:,}</h2><p>Estimated Likes</p></div>', unsafe_allow_html=True)
    with i2:
        st.markdown(f'<div class="stat-card"><h2 style="color:#1877F2;">💬 {est_comments:,}</h2><p>Estimated Comments</p></div>', unsafe_allow_html=True)
    with i3:
        st.markdown(f'<div class="stat-card"><h2 style="color:#2e7d32;">🔁 {est_shares:,}</h2><p>Estimated Shares</p></div>', unsafe_allow_html=True)
    with i4:
        st.markdown(f'<div class="stat-card"><h2 style="color:#f57c00;">👁️ {views:,}</h2><p>Total Views</p></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    # Charts
    ch1, ch2 = st.columns(2)

    with ch1:
        st.markdown('<div class="section-title">📉 Feature Overview</div>', unsafe_allow_html=True)
        fig, ax = plt.subplots(figsize=(6, 4), facecolor='white')
        ax.set_facecolor('#f5f7fa')
        names = ['Content Type','Category','Views','Followers',
                 'Hour','Hashtags','Length','Sentiment','Tier','Media','Verified']
        colors = ['#1877F2' if v >= 0 else '#e53935' for v in scaled[0]]
        ax.barh(names, scaled[0], color=colors)
        ax.tick_params(colors='#333')
        ax.set_xlabel("Normalized Value", color='#333')
        ax.spines[:].set_color('#ddd')
        ax.set_title("Input Features (Normalized)", color='#333', fontweight='bold')
        st.pyplot(fig)

    with ch2:
        st.markdown('<div class="section-title">🏆 GNN vs Random Forest</div>', unsafe_allow_html=True)
        fig2, ax2 = plt.subplots(figsize=(6, 4), facecolor='white')
        ax2.set_facecolor('#f5f7fa')
        bar_models = ['Random Forest', 'GNN (Ours)']
        scores = [0.697, 0.7785]
        bars = ax2.bar(bar_models, scores, color=['#90a4ae', '#1877F2'], width=0.4)
        ax2.set_ylim(0, 1)
        ax2.set_ylabel('R² Score', color='#333')
        ax2.tick_params(colors='#333')
        ax2.spines[:].set_color('#ddd')
        ax2.set_title("Model Comparison (R² Score)", color='#333', fontweight='bold')
        for bar, score in zip(bars, scores):
            ax2.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 0.02,
                     f'{score}', ha='center', color='#333', fontweight='bold')
        st.pyplot(fig2)

    # Pie chart
    st.markdown('<div class="section-title">📊 Interaction Breakdown</div>', unsafe_allow_html=True)
    col_pie, col_space = st.columns([1, 1])
    with col_pie:
        fig3, ax3 = plt.subplots(figsize=(5, 4), facecolor='white')
        ax3.set_facecolor('white')
        pie_labels = ['Likes', 'Comments', 'Shares']
        pie_values = [est_likes, est_comments, est_shares]
        pie_colors = ['#e53935', '#1877F2', '#2e7d32']
        ax3.pie(pie_values, labels=pie_labels, colors=pie_colors,
                autopct='%1.1f%%', startangle=90,
                textprops={'color': '#333', 'fontsize': 12})
        ax3.set_title("Estimated Interaction Distribution",
                      color='#333', fontweight='bold')
        st.pyplot(fig3)

# ── Footer ────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    Graduation Project 2026 &nbsp;|&nbsp;
    Graph Neural Network Approach for Social Media Post Influence Prediction
</div>
""", unsafe_allow_html=True)
