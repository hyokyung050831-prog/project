import streamlit as st
import numpy as np
import pandas as pd
import tensorflow as tf
from datetime import date
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import subprocess
subprocess.run(['pip', 'install', 'koreanize-matplotlib'], capture_output=True)
import koreanize_matplotlib
plt.rcParams['axes.unicode_minus'] = False

# ── 상수 정의 ─────────────────────────────────────────────
AIRPORTS = sorted(['ATL','BOS','CLT','DEN','DFW','DTW','EWR','IAD',
                   'JFK','LAX','LGA','MIA','MSP','ORD','PHL','SFO'])

AIRPORT_NAMES = {
    'ATL': '애틀랜타 (ATL)', 'BOS': '보스턴 (BOS)', 'CLT': '샬럿 (CLT)',
    'DEN': '덴버 (DEN)',     'DFW': '댈러스 (DFW)', 'DTW': '디트로이트 (DTW)',
    'EWR': '뉴어크 (EWR)',   'IAD': '워싱턴 덜레스 (IAD)', 'JFK': '뉴욕 JFK (JFK)',
    'LAX': '로스앤젤레스 (LAX)', 'LGA': '뉴욕 라과디아 (LGA)', 'MIA': '마이애미 (MIA)',
    'MSP': '미니애폴리스 (MSP)', 'ORD': '시카고 (ORD)', 'PHL': '필라델피아 (PHL)',
    'SFO': '샌프란시스코 (SFO)'
}

WEEKDAYS_ORDER = ['Friday','Monday','Saturday','Sunday','Thursday','Tuesday','Wednesday']

CLASS_NAMES = [
    '4월 하순','5월 상순','5월 중순','5월 하순',
    '6월 상순','6월 중순','6월 하순',
    '7월 상순','7월 중순','7월 하순',
    '8월 상순','8월 중순','8월 하순',
    '9월 상순','9월 중순','9월 하순'
]

CLASS_TO_MONTH = [4,5,5,5,6,6,6,7,7,7,8,8,8,9,9,9]

import joblib

scaler = joblib.load(os.path.join(os.path.dirname(__file__), 'scaler.pkl'))

DAY_MEAN = scaler.mean_[0]
DAY_STD = scaler.scale_[0]
WOM_MEAN = scaler.mean_[1]
WOM_STD = scaler.scale_[1]

# ── 모델 로드 ─────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def load_model():
    model_path = os.path.join(os.path.dirname(__file__), 'flight_model.h5')
    return tf.keras.models.load_model(model_path)

# ── 피처 생성 함수 ─────────────────────────────────────────
def get_week_of_month(d: date) -> int:
    first_day = d.replace(day=1)
    adjusted = d.day + first_day.weekday()
    return int(np.ceil(adjusted / 7.0))

def build_features(dep_airport, arr_airport, flight_date, is_nonstop):
    month        = flight_date.month
    day_scaled   = (flight_date.day - DAY_MEAN) / DAY_STD
    wom_scaled   = (get_week_of_month(flight_date) - WOM_MEAN) / WOM_STD
    nonstop      = 1 if is_nonstop else 0
    weekday_name = flight_date.strftime('%A')

    dep_ohe = [1 if a == dep_airport else 0 for a in AIRPORTS]
    arr_ohe = [1 if a == arr_airport else 0 for a in AIRPORTS]
    wd_ohe  = [1 if w == weekday_name else 0 for w in WEEKDAYS_ORDER]

    features = [month, day_scaled, wom_scaled, nonstop] + dep_ohe + arr_ohe + wd_ohe
    return np.array(features, dtype=np.float32).reshape(1, -1)

# ── 추천 후처리 ────────────────────────────────────────────
def get_combined_probs(pred_month, pred_period):
    probs = np.zeros(16)
    month_probs  = pred_month[0]
    period_probs = pred_period[0]

    for cls_idx in range(16):
        m_idx = CLASS_TO_MONTH[cls_idx] - 4
        if cls_idx == 0:
            p_idx = 2
        elif cls_idx <= 3:
            p_idx = cls_idx - 1
        elif cls_idx <= 6:
            p_idx = cls_idx - 4
        elif cls_idx <= 9:
            p_idx = cls_idx - 7
        elif cls_idx <= 12:
            p_idx = cls_idx - 10
        else:
            p_idx = cls_idx - 13
        probs[cls_idx] = month_probs[m_idx] * period_probs[p_idx]

    probs = np.exp(probs * 3)
    probs /= probs.sum()
    return probs

def filter_future_classes(probs, flight_date):
    filtered = probs.copy()
    for cls_idx in range(16):
        if CLASS_TO_MONTH[cls_idx] >= flight_date.month:
            filtered[cls_idx] = 0.0
    if filtered.sum() == 0:
        return probs
    filtered /= filtered.sum()
    return filtered

# ── Streamlit UI ───────────────────────────────────────────
st.set_page_config(page_title="항공권 최적 예매 시기 추천", page_icon="✈️", layout="centered")

st.markdown("""
<style>
h1 a, h2 a, h3 a, h4 a, h5 a, h6 a { display: none !important; }
[data-testid="stAppViewBlockContainer"] { opacity: 1 !important; }
</style>
""", unsafe_allow_html=True)

st.title("✈️ 항공권 최적 예매 시기 추천")
st.markdown("미국 국내선 여름 성수기(6~9월) 출발 항공편의 **가장 저렴할 것으로 예상되는 예매 시기**를 추천해 드립니다.")
st.divider()

# ── 입력 폼 ────────────────────────────────────────────────
col1, col2 = st.columns(2)
with col1:
    dep_label = st.selectbox("🛫 출발 공항", options=AIRPORTS,
                              format_func=lambda x: AIRPORT_NAMES[x],
                              index=AIRPORTS.index('JFK'))
with col2:
    arr_options = [a for a in AIRPORTS if a != dep_label]
    arr_label = st.selectbox("🛬 도착 공항", options=arr_options,
                              format_func=lambda x: AIRPORT_NAMES[x],
                              index=arr_options.index('LAX') if 'LAX' in arr_options else 0)

st.markdown("**📅 출발 날짜**")
col3, col4 = st.columns(2)
with col3:
    flight_month = st.selectbox("출발 월", options=[6, 7, 8, 9],
                                 format_func=lambda x: f"{x}월", index=1)
with col4:
    flight_day = st.number_input("출발 일", min_value=1, max_value=31, value=15, step=1)

is_nonstop = st.radio("✈️ 직항 여부", options=[True, False],
                       format_func=lambda x: "직항" if x else "경유",
                       horizontal=True)

st.divider()
predict_btn = st.button("🔍 최적 예매 시기 추천받기", use_container_width=True, type="primary")

# ── 예측 실행 ──────────────────────────────────────────────
if predict_btn:
    try:
        flight_date = date(2022, flight_month, int(flight_day))
    except ValueError:
        st.error(f"⚠️ {flight_month}월에는 {int(flight_day)}일이 없습니다.")
        st.stop()

    if dep_label == arr_label:
        st.error("⚠️ 출발 공항과 도착 공항이 같습니다.")
        st.stop()

    with st.spinner("모델이 예측 중입니다..."):
        try:
            model = load_model()
            X = build_features(dep_label, arr_label, flight_date, is_nonstop)
            pred_month, pred_period = model.predict(X, verbose=0)
            probs = get_combined_probs(pred_month, pred_period)
            probs_filtered = filter_future_classes(probs, flight_date)
            top3_idx = np.argsort(probs_filtered)[::-1][:3]
        except Exception as e:
            st.error(f"모델 로드/예측 오류: {e}")
            st.stop()

    # ── 결과 헤더 ────────────────────────────────────────
    st.success("✅ 예측 완료!")
    route_str  = f"{AIRPORT_NAMES[dep_label]} → {AIRPORT_NAMES[arr_label]}"
    nonstop_str = "직항" if is_nonstop else "경유"
    st.markdown(f"### 🗓️ {route_str} | {flight_date.month}월 {flight_date.day}일 출발 ({nonstop_str})")
    st.divider()

    # ── Top-3 메트릭 ─────────────────────────────────────
    medals = ["🥇", "🥈", "🥉"]
    st.markdown("#### 📌 Top-3 최적 예매 시기")
    cols = st.columns(3)
    for rank, (col, idx) in enumerate(zip(cols, top3_idx)):
        with col:
            pct = probs_filtered[idx] * 100
            st.metric(label=f"{medals[rank]} {rank+1}위",
                      value=CLASS_NAMES[idx],
                      delta=f"저렴할 확률 {pct:.1f}%")

    st.markdown(f"**💡 최종 추천:** **{CLASS_NAMES[top3_idx[0]]}** 에 예매하세요! "
                f"(저렴할 확률 {probs_filtered[top3_idx[0]]*100:.1f}%)")
    st.divider()

    # ── 차트 1: Top-3 원그래프 ───────────────────────────
    st.markdown("#### 🥧 Top-3 예매 시기 저렴할 확률 비교")

    top3_names = [CLASS_NAMES[i] for i in top3_idx]
    top3_pcts  = [probs_filtered[i] * 100 for i in top3_idx]

    # 갭을 explode로 표현: 1위는 크게, 2위 중간, 3위 없음
    gap_1 = top3_pcts[0] - top3_pcts[1]  # 1위 vs 2위 차이
    gap_2 = top3_pcts[1] - top3_pcts[2]  # 2위 vs 3위 차이
    max_gap = max(gap_1, gap_2, 1)
    explode = (
        min(0.12, 0.04 + gap_1 / max_gap * 0.08),
        min(0.06, 0.02 + gap_2 / max_gap * 0.04),
        0.0
    )

    colors_pie = ['#1A56DB', '#60A5FA', '#BFDBFE']

    fig1, ax1 = plt.subplots(figsize=(7, 5))
    wedges, texts, autotexts = ax1.pie(
        top3_pcts,
        labels=top3_names,
        autopct=lambda p: f'{p:.1f}%',
        explode=explode,
        colors=colors_pie,
        startangle=120,
        pctdistance=0.72,
        labeldistance=1.12,
        wedgeprops=dict(linewidth=2, edgecolor='white'),
        textprops=dict(fontsize=12)
    )
    for at in autotexts:
        at.set_fontsize(12)
        at.set_fontweight('bold')
        at.set_color('white')

    # 중앙에 1위 강조
    ax1.text(0, 0, f"1위\n{CLASS_NAMES[top3_idx[0]]}\n{top3_pcts[0]:.1f}%",
             ha='center', va='center', fontsize=11, fontweight='bold', color='#1A3A6B',
             bbox=dict(boxstyle='round,pad=0.4', facecolor='#EFF6FF', edgecolor='#1A56DB', linewidth=1.5))

    ax1.set_title('Top-3 예매 시기별 저렴할 확률\n(조각 크기 = 확률, 간격 = 1·2위 차이)',
                  fontsize=12, fontweight='bold', pad=16)
    st.pyplot(fig1)
    plt.close(fig1)

    st.divider()

    # ── 차트 2: 월별 확률 (위) ────────────────────────────
    st.markdown("#### 📈 월별 · 시기별 저렴할 확률 분포")

    month_labels = ['4월','5월','6월','7월','8월','9월']
    month_probs  = [0.0] * 6
    for cls_idx, m in enumerate(CLASS_TO_MONTH):
        month_probs[m - 4] += probs_filtered[cls_idx]

    best_m = int(np.argmax(month_probs))

    fig2, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(9, 9))
    fig2.subplots_adjust(hspace=0.55)

    # ── 위: 월별 막대 ──
    bar_colors_m = []
    for i in range(6):
        gap_to_best = month_probs[best_m] - month_probs[i]
        if i == best_m:
            bar_colors_m.append('#1A56DB')
        elif gap_to_best < 0.10:
            bar_colors_m.append('#60A5FA')
        else:
            bar_colors_m.append('#BFDBFE')

    bars_m = ax_top.bar(month_labels, [p * 100 for p in month_probs],
                         color=bar_colors_m, edgecolor='white', width=0.6)
    for bar, p in zip(bars_m, month_probs):
        if p > 0:
            ax_top.text(bar.get_x() + bar.get_width() / 2,
                        bar.get_height() + 0.6,
                        f'{p*100:.1f}%', ha='center', fontsize=10, fontweight='bold')

    # 1위와 나머지 갭 화살표
    max_val = max(month_probs) * 100
    second_val = sorted([p * 100 for p in month_probs], reverse=True)[1]
    if max_val - second_val > 3:
        second_m = sorted(range(6), key=lambda i: month_probs[i], reverse=True)[1]
        ax_top.annotate('',
            xy=(second_m, second_val + 1),
            xytext=(best_m, max_val + 1),
            arrowprops=dict(arrowstyle='<->', color='#DC2626', lw=1.5))
        ax_top.text((best_m + second_m) / 2, max(max_val, second_val) + 3,
                    f'차이 {max_val - second_val:.1f}%p',
                    ha='center', fontsize=9, color='#DC2626', fontweight='bold')

    ax_top.set_title('월별 저렴할 확률 합계', fontsize=12, fontweight='bold')
    ax_top.set_ylabel('저렴할 확률 (%)')
    ax_top.set_ylim(0, max(month_probs) * 100 * 1.35)
    ax_top.spines['top'].set_visible(False)
    ax_top.spines['right'].set_visible(False)

    # 범례
    legend_patches = [
        mpatches.Patch(color='#1A56DB', label='1위 월'),
        mpatches.Patch(color='#60A5FA', label='근접 (10%p 이내)'),
        mpatches.Patch(color='#BFDBFE', label='그 외'),
    ]
    ax_top.legend(handles=legend_patches, loc='upper right', fontsize=9,
                  framealpha=0.9, edgecolor='#CBD5E1')

    # ── 아래: 상중하순 16개 막대 ──
    bar_colors2 = []
    for i in range(16):
        if i == top3_idx[0]:
            bar_colors2.append('#1A56DB')
        elif i == top3_idx[1]:
            bar_colors2.append('#60A5FA')
        elif i == top3_idx[2]:
            bar_colors2.append('#93C5FD')
        else:
            bar_colors2.append('#DBEAFE')

    bars2 = ax_bot.bar(range(16), probs_filtered * 100,
                        color=bar_colors2, edgecolor='white', width=0.7)

    # 1·2위 갭 화살표
    p1 = probs_filtered[top3_idx[0]] * 100
    p2 = probs_filtered[top3_idx[1]] * 100
    p3 = probs_filtered[top3_idx[2]] * 100
    if p1 - p2 > 1:
        ax_bot.annotate('',
            xy=(top3_idx[1], p2 + 0.5),
            xytext=(top3_idx[0], p1 + 0.5),
            arrowprops=dict(arrowstyle='<->', color='#DC2626', lw=1.5))
        mid_x = (top3_idx[0] + top3_idx[1]) / 2
        ax_bot.text(mid_x, max(p1, p2) + 2.5,
                    f'1↔2위\n{p1-p2:.1f}%p',
                    ha='center', fontsize=8, color='#DC2626', fontweight='bold')

    ax_bot.set_xticks(range(16))
    ax_bot.set_xticklabels([n.replace('월 ', '월\n') for n in CLASS_NAMES],
                             fontsize=8, rotation=0, ha='center')
    ax_bot.set_title('상·중·하순별 저렴할 확률', fontsize=12, fontweight='bold')
    ax_bot.set_ylabel('저렴할 확률 (%)')
    ax_bot.set_ylim(0, p1 * 1.4)
    ax_bot.spines['top'].set_visible(False)
    ax_bot.spines['right'].set_visible(False)

    legend_patches2 = [
        mpatches.Patch(color='#1A56DB', label='1위'),
        mpatches.Patch(color='#60A5FA', label='2위'),
        mpatches.Patch(color='#93C5FD', label='3위'),
        mpatches.Patch(color='#DBEAFE', label='그 외'),
    ]
    ax_bot.legend(handles=legend_patches2, loc='upper right', fontsize=9,
                  framealpha=0.9, edgecolor='#CBD5E1')

    st.pyplot(fig2)
    plt.close(fig2)

# ── 하단 안내 ──────────────────────────────────────────────
st.divider()
st.caption("📌 본 추천은 2022년 Expedia 미국 국내선 데이터 기반 딥러닝 모델의 예측 결과이며, 실제 가격과 다를 수 있습니다.")