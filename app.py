import streamlit as st
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
import re
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

# 設定頁面
st.set_page_config(
    page_title="AI/Human 文章偵測器",
    page_icon="🤖",
    layout="wide"
)

# 自訂 CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        text-align: center;
        color: #666;
        margin-bottom: 2rem;
    }
</style>
""", unsafe_allow_html=True)

# 標題
st.markdown('<div class="main-header">🤖 AI / Human 文章偵測器</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">輸入文本，立即判斷是由 AI 還是人類撰寫</div>', unsafe_allow_html=True)

# 建立一些訓練範例（簡化版，實際應用需要更多數據）
@st.cache_resource
def load_model():
    # AI 生成文章的特徵：較制式、結構化、用詞正式
    ai_samples = [
        "人工智慧是當今科技領域最重要的發展之一。它在醫療、金融和教育等領域都有廣泛的應用。通過機器學習和深度學習技術，AI 系統可以自動學習和改進。",
        "氣候變遷是全球面臨的重大挑戰。科學家們一致認為，人類活動是主要原因。我們需要採取緊急行動，減少碳排放，保護地球環境。",
        "健康飲食對身體非常重要。均衡攝取各種營養素可以增強免疫系統。建議每天食用五種不同顏色的蔬菜水果，保持充足的水分攝取。",
        "數位轉型已成為企業發展的必然趨勢。透過雲端運算、大數據分析和物聯網技術，企業能夠提升效率並改善客戶體驗。這是一個持續演進的過程。",
        "教育是社會進步的基石。隨著科技發展，線上學習變得越來越普及。這為學生提供了更多靈活的學習機會，促進了教育公平。",
        "網路安全在數位時代至關重要。企業和個人都需要提高警覺，採取適當的防護措施。定期更新密碼和使用多重身份驗證是基本的安全實踐。",
        "可再生能源是未來能源發展的方向。太陽能、風能和水力發電等清潔能源技術正在快速發展。這些技術有助於減少對化石燃料的依賴。",
    ]
    
    # 人類文章特徵：較口語化、有個人觀點、用詞較靈活
    human_samples = [
        "說真的，我覺得現在 AI 發展太快了啦！有時候看到那些生成的圖片，真的會嚇一跳。不過也挺有趣的就是了 XD",
        "最近天氣超怪的，昨天還穿短袖今天就冷死了...全球暖化這件事真的不能再拖了吧？我們這代人要負責啊！",
        "早餐我通常就吃個麵包配咖啡，雖然知道不太健康，但趕時間嘛～有時候週末會煎個蛋加培根，那才叫享受！",
        "我們公司最近在搞什麼數位轉型，說實話我不太懂這些新玩意兒。不過看起來好像能讓工作輕鬆一點？希望啦...",
        "當老師真的不容易，尤其是疫情之後要搞線上教學，一堆技術問題超頭痛的。但看到學生有進步還是很開心啦！",
        "密碼這種東西我真的記不住，每次都要重設...雖然知道要設複雜一點，但真的很麻煩耶。有沒有更簡單的方法啊？",
        "太陽能板裝在屋頂上其實還不錯，電費有省到一些。就是初期投資有點貴，要好幾年才回本。但想到環保還是值得的！",
    ]
    
    # 擴充訓練資料
    texts = ai_samples * 3 + human_samples * 3
    labels = [1] * len(ai_samples) * 3 + [0] * len(human_samples) * 3  # 1=AI, 0=Human
    
    # 訓練模型
    vectorizer = TfidfVectorizer(max_features=100, ngram_range=(1, 2))
    X = vectorizer.fit_transform(texts)
    
    clf = RandomForestClassifier(n_estimators=100, random_state=42)
    clf.fit(X, labels)
    
    return vectorizer, clf

# 提取文本特徵
def extract_features(text):
    features = {}
    
    # 基本統計
    features['length'] = len(text)
    features['word_count'] = len(text.split())
    features['avg_word_length'] = np.mean([len(word) for word in text.split()]) if text.split() else 0
    
    # 標點符號使用
    features['exclamation_count'] = text.count('!')
    features['question_count'] = text.count('?')
    features['ellipsis_count'] = text.count('...')
    
    # 口語化指標
    oral_markers = ['啦', '嘛', '耶', '喔', '哦', '欸', '齁', 'XD', 'www', '～']
    features['oral_markers'] = sum(text.count(marker) for marker in oral_markers)
    
    # 正式用語
    formal_markers = ['因此', '然而', '此外', '綜上所述', '總而言之', '由此可見', '透過', '藉由']
    features['formal_markers'] = sum(text.count(marker) for marker in formal_markers)
    
    return features

# 載入模型
vectorizer, clf = load_model()

# 主要介面
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("📝 輸入文本")
    user_text = st.text_area(
        "請輸入要檢測的文章內容：",
        height=300,
        placeholder="在此輸入文字...\n\n範例：\n- AI風格：「人工智慧技術正在快速發展，為各行各業帶來創新機會。」\n- 人類風格：「說真的，AI 現在發展超快的啦！有時候真的很神奇 XD」"
    )
    
    analyze_button = st.button("🔍 開始分析", use_container_width=True, type="primary")

with col2:
    st.subheader("ℹ️ 使用說明")
    st.info("""
    **如何使用：**
    1. 在左側輸入文本
    2. 點擊「開始分析」
    3. 查看偵測結果
    
    **判斷依據：**
    - 用詞正式度
    - 句子結構
    - 標點符號使用
    - 口語化程度
    """)

# 分析結果
if analyze_button and user_text.strip():
    st.markdown("---")
    st.subheader("📊 分析結果")
    
    # 預測
    X_test = vectorizer.transform([user_text])
    prediction_proba = clf.predict_proba(X_test)[0]
    
    human_prob = prediction_proba[0] * 100
    ai_prob = prediction_proba[1] * 100
    
    # 提取特徵
    features = extract_features(user_text)
    
    # 顯示主要結果
    col_result1, col_result2 = st.columns(2)
    
    with col_result1:
        st.metric(
            label="🤖 AI 撰寫機率",
            value=f"{ai_prob:.1f}%",
            delta=f"{ai_prob - 50:.1f}%" if ai_prob > 50 else None
        )
    
    with col_result2:
        st.metric(
            label="👤 人類撰寫機率",
            value=f"{human_prob:.1f}%",
            delta=f"{human_prob - 50:.1f}%" if human_prob > 50 else None
        )
    
    # 判斷結論
    if ai_prob > 70:
        st.success("🤖 **判斷結果：這篇文章很可能是 AI 生成的**")
        st.write("文本特徵顯示出較高的結構化和正式化風格。")
    elif human_prob > 70:
        st.success("👤 **判斷結果：這篇文章很可能是人類撰寫的**")
        st.write("文本特徵顯示出較高的個人化和口語化風格。")
    else:
        st.warning("🤔 **判斷結果：無法確定**")
        st.write("文本特徵介於 AI 和人類風格之間，需要更多資訊。")
    
    # 視覺化 - 機率分布
    col_viz1, col_viz2 = st.columns(2)
    
    with col_viz1:
        # 圓餅圖
        fig_pie = go.Figure(data=[go.Pie(
            labels=['AI 生成', '人類撰寫'],
            values=[ai_prob, human_prob],
            hole=0.4,
            marker_colors=['#FF6B6B', '#4ECDC4']
        )])
        fig_pie.update_layout(
            title="機率分布",
            height=300,
            showlegend=True
        )
        st.plotly_chart(fig_pie, use_container_width=True)
    
    with col_viz2:
        # 長條圖
        fig_bar = go.Figure(data=[
            go.Bar(
                x=['AI 生成', '人類撰寫'],
                y=[ai_prob, human_prob],
                marker_color=['#FF6B6B', '#4ECDC4'],
                text=[f'{ai_prob:.1f}%', f'{human_prob:.1f}%'],
                textposition='auto',
            )
        ])
        fig_bar.update_layout(
            title="機率比較",
            yaxis_title="機率 (%)",
            height=300,
            yaxis_range=[0, 100]
        )
        st.plotly_chart(fig_bar, use_container_width=True)
    
    # 文本特徵分析
    st.markdown("### 📈 文本特徵分析")
    
    col_feat1, col_feat2, col_feat3 = st.columns(3)
    
    with col_feat1:
        st.metric("字數", f"{features['word_count']} 字")
        st.metric("平均字長", f"{features['avg_word_length']:.1f}")
    
    with col_feat2:
        st.metric("驚嘆號", features['exclamation_count'])
        st.metric("問號", features['question_count'])
    
    with col_feat3:
        st.metric("口語化標記", features['oral_markers'])
        st.metric("正式用語", features['formal_markers'])
    
    # 特徵雷達圖
    categories = ['結構化', '正式度', '簡潔度', '口語化']
    
    # 計算各項指標（0-10分）
    structure_score = min(10, features['formal_markers'] * 2)
    formality_score = max(0, 10 - features['oral_markers'] * 2)
    conciseness_score = min(10, 10 - features['ellipsis_count'] * 2)
    oral_score = min(10, features['oral_markers'] * 2 + features['exclamation_count'])
    
    ai_style_values = [structure_score, formality_score, conciseness_score, 10 - oral_score]
    
    fig_radar = go.Figure()
    
    fig_radar.add_trace(go.Scatterpolar(
        r=ai_style_values + [ai_style_values[0]],
        theta=categories + [categories[0]],
        fill='toself',
        name='文本特徵',
        line_color='#FF6B6B'
    ))
    
    fig_radar.update_layout(
        polar=dict(
            radialaxis=dict(visible=True, range=[0, 10])
        ),
        showlegend=True,
        title="文體特徵分析",
        height=400
    )
    
    st.plotly_chart(fig_radar, use_container_width=True)
    
    # 詳細特徵表格
    with st.expander("🔍 查看詳細特徵"):
        features_df = pd.DataFrame([features]).T
        features_df.columns = ['數值']
        st.dataframe(features_df, use_container_width=True)

elif analyze_button:
    st.warning("⚠️ 請先輸入文本內容")

# 側邊欄
with st.sidebar:
    st.header("關於此專案")
    st.write("""
    這是一個簡單的 AI/Human 文章偵測器，使用機器學習技術來判斷文本是否由 AI 生成。
    
    **技術棧：**
    - Streamlit（UI）
    - scikit-learn（機器學習）
    - Plotly（視覺化）
    
    **模型說明：**
    - 使用 TF-IDF 特徵提取
    - Random Forest 分類器
    - 結合文本統計特徵
    """)
    
    st.markdown("---")
    
    st.header("範例文本")
    
    if st.button("載入 AI 風格範例"):
        st.session_state['sample_text'] = "人工智慧技術在當今社會扮演著越來越重要的角色。透過機器學習和深度學習演算法，AI 系統能夠自動從大量資料中學習模式。這項技術已被廣泛應用於醫療診斷、金融分析、自動駕駛等多個領域。隨著運算能力的提升和資料量的增長，AI 的表現持續改善，為人類社會帶來前所未有的便利。"
        st.rerun()
    
    if st.button("載入人類風格範例"):
        st.session_state['sample_text'] = "最近 AI 真的超紅的啦！到處都在討論 ChatGPT 什麼的。說真的，用起來是挺方便的，但有時候覺得怪怪的，好像太完美了？哈哈。我朋友說他用 AI 寫報告，結果老師一眼就看出來了 XD 所以還是要小心用啊～不過這技術發展真的很快，不知道未來會變怎樣耶！"
        st.rerun()
    
    # 如果有範例文本，顯示它
    if 'sample_text' in st.session_state:
        st.text_area("範例內容", st.session_state['sample_text'], height=200, disabled=True)
        if st.button("清除範例"):
            del st.session_state['sample_text']
            st.rerun()

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666;'>Made with ❤️ using Streamlit | AI Detector v1.0</div>",
    unsafe_allow_html=True
)
