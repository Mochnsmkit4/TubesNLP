import streamlit as st
import joblib

# ===============================
# LOAD MODEL DAN VECTORIZER
# ===============================
models = joblib.load("models.pkl")
tfidf = joblib.load("tfidf.pkl")
model_lr = models["logistic"]

# ===============================
# PAGE CONFIG
# ===============================
st.set_page_config(
    page_title="Sistem Deteksi Spam Email",
    page_icon="📧",
    layout="wide"
)

# ===============================
# CUSTOM CSS (UI MODERN)
# ===============================
st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #667eea, #764ba2);
    font-family: 'Inter', 'Segoe UI', sans-serif;
}

.wrapper {
    padding: 4rem 5rem;
}

.main-title {
    font-size: 44px;
    font-weight: 800;
    color: white;
    line-height: 1.2;
}

.main-desc {
    margin-top: 18px;
    font-size: 16px;
    color: #e5e7eb;
    max-width: 520px;
}

.glass-card {
    background: rgba(255,255,255,0.15);
    backdrop-filter: blur(16px);
    border-radius: 20px;
    padding: 2rem;
    box-shadow: 0 25px 40px rgba(0,0,0,0.25);
}

.input-label {
    font-size: 16px;
    font-weight: 600;
    color: white;
    margin-bottom: 10px;
}

textarea {
    border-radius: 14px !important;
    padding: 14px !important;
}

.stButton>button {
    background: linear-gradient(135deg, #111827, #000000);
    color: white;
    border-radius: 14px;
    padding: 0.7rem;
    font-weight: 600;
    width: 100%;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: translateY(-2px);
    box-shadow: 0 10px 25px rgba(0,0,0,0.4);
}

.result-box {
    margin-top: 20px;
    padding: 1.2rem;
    border-radius: 16px;
    text-align: center;
    font-size: 16px;
    font-weight: 600;
}

.result-spam {
    background: rgba(239,68,68,0.18);
    color: #fee2e2;
    border: 1px solid rgba(239,68,68,0.5);
}

.result-ham {
    background: rgba(34,197,94,0.18);
    color: #dcfce7;
    border: 1px solid rgba(34,197,94,0.5);
}

.footer {
    margin-top: 80px;
    text-align: center;
    font-size: 14px;
    color: #e5e7eb;
}
</style>
""", unsafe_allow_html=True)

# ===============================
# LAYOUT
# ===============================
col1, col2 = st.columns([1.3, 1])

with col1:
    st.markdown('<div class="wrapper">', unsafe_allow_html=True)
    st.markdown(
        '<div class="main-title">Kemana emailmu akan pergi?<br>Deteksi spam secara cerdas!</div>',
        unsafe_allow_html=True
    )
    st.markdown("""
        <div class="main-desc">
        Sistem ini mendeteksi apakah sebuah email termasuk <b>Spam</b> atau
        <b>Non-Spam (Ham)</b> menggunakan metode <i>TF-IDF</i> dan
        <i>Logistic Regression</i>.
        </div>
    """, unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col2:

    st.markdown('<div class="input-label">Masukkan isi pesan email 👇</div>', unsafe_allow_html=True)

    email_text = st.text_area(
        "Pesan Email",
        placeholder="Contoh: Anda memenangkan hadiah besar! Klik di sini..."
    )

    if st.button("Deteksi Sekarang ➜"):
        if email_text.strip() != "":
            vectorized_text = tfidf.transform([email_text])

            proba = model_lr.predict_proba(vectorized_text)[0]
            spam_prob = proba[1] * 100
            ham_prob = proba[0] * 100

            prediction = model_lr.predict(vectorized_text)[0]

            if prediction == 1:
                st.markdown(
                    f"""
                    <div class="result-box result-spam">
                    🚨 <b>HASIL: SPAM</b><br><br>
                    Spam: {spam_prob:.2f}%<br>
                    Non-Spam: {ham_prob:.2f}%
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.progress(int(spam_prob))
            else:
                st.markdown(
                    f"""
                    <div class="result-box result-ham">
                    ✅ <b>HASIL: NON-SPAM (HAM)</b><br><br>
                    Spam: {spam_prob:.2f}%<br>
                    Non-Spam: {ham_prob:.2f}%
                    </div>
                    """,
                    unsafe_allow_html=True
                )
                st.progress(int(ham_prob))
        else:
            st.warning("Silakan masukkan isi email terlebih dahulu.")

    st.markdown('</div>', unsafe_allow_html=True)

# ===============================
# FOOTER
# ===============================
st.markdown("""
<div class="footer">
<b>Kelompok 3</b><br>
Salwa Nurazizah (10222154) •
Tiara Kurniawati (10222155) •
Muhamad Nurul Awalin (10222149)<br><br>
© 2025 | Sistem Deteksi Spam Email
</div>
""", unsafe_allow_html=True)
