import streamlit as st
import pickle
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import nltk
from nltk.stem import PorterStemmer
from nltk.corpus import stopwords
import string

# --- 1. Page Configuration ---
st.set_page_config(page_title="SMS/Email Spam Detection", page_icon="📧", layout="wide")

# --- 2. NLTK Setup ---
@st.cache_resource
def download_nltk_data():
    nltk.download('punkt')
    nltk.download('stopwords')
    nltk.download('punkt_tab')

download_nltk_data()

# --- 3. Custom Preprocessing Function (Crucial for Accuracy) ---
def transform_text(text):
    # Convert to lowercase
    text = text.lower()
    # Tokenization
    text = nltk.word_tokenize(text)
    
    y = []
    ps = PorterStemmer()
    stop_words = set(stopwords.words('english'))
    
    for i in text:
        # Remove special characters, stopwords, and punctuation, then stem
        if i.isalnum() and i not in stop_words and i not in string.punctuation:
            y.append(ps.stem(i))
            
    return " ".join(y)

# --- 4. Load Model Assets ---
@st.cache_resource
def load_assets():
    # Ensure you saved your bundle as 'spam_ensemble_model.pkl' in your notebook
    try:
        with open('spam_ensemble_model.pkl', 'rb') as f:
            bundle = pickle.load(f)
        return bundle['model'], bundle['vectorizer'], bundle['label_encoder']
    except FileNotFoundError:
        return None, None, None

model, vectorizer, le = load_assets()

# --- 5. Sidebar Navigation ---
st.sidebar.title("📌 Navigation")
page = st.sidebar.radio("Go to", ["Live Predictor", "Select Data"])

# Accuracy Settings in Sidebar
st.sidebar.divider()
st.sidebar.subheader("⚙️ Prediction Settings")
threshold = st.sidebar.slider("Spam Sensitivity Threshold", 0.0, 1.0, 0.5, 0.05)
st.sidebar.caption("Lower threshold = More sensitive to spam. Higher = More strict.")

# --- 6. Page 1: Live Predictor ---
if page == "Live Predictor":
    st.title("📧 SMS/Email Spam Detection")
    st.markdown("### Identify Spam with Machine Learning")
    
    if model is None:
        st.error("⚠️ **Model Bundle Not Found!** Please ensure `spam_ensemble_model.pkl` is in the same folder.")
        st.stop()

    input_text = st.text_area("Message Content", placeholder="Enter the text of the email or SMS here...", height=200)

    if st.button("Analyze Message"):
        if input_text.strip() == "":
            st.warning("Please enter some text first.")
        else:
            with st.spinner('Analyzing patterns...'):
                # Step 1: Preprocess
                transformed_msg = transform_text(input_text)
                
                # Step 2: Vectorize
                vector_input = vectorizer.transform([transformed_msg]).toarray()
                
                # Step 3: Predict Probability
                # Using predict_proba ensures we can tune sensitivity
                prob = model.predict_proba(vector_input)[0]
                spam_probability = prob[1] # Probability of index 1 (Spam)
                
                # Step 4: Display Results
                st.divider()
                col1, col2 = st.columns(2)
                
                with col1:
                    if spam_probability >= threshold:
                        st.error(f"## Result: **SPAM** 🚨")
                    else:
                        st.success(f"## Result: **NOT SPAM** ✅")
                
                with col2:
                    st.metric("Spam Probability", f"{spam_probability*100:.2f}%")
                    st.progress(spam_probability)

# --- 7. Page 2: Select Data (Training/Testing) ---
elif page == "Select Data":
    st.title("📊 Data Explorer")
    
    try:
        df = pd.read_csv('merged_data.csv')
        
        # Replicate your notebook's split
        train_df, test_df = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df['LABEL']
        )
        
        data_choice = st.radio("Choose Dataset Partition:", ["Training Data", "Testing Data"], horizontal=True)
        
        selected_df = train_df if data_choice == "Training Data" else test_df
        
        st.info(f"Displaying **{data_choice}**: {len(selected_df)} records")
        st.dataframe(selected_df, use_container_width=True)

        # Visualizations
        st.divider()
        col_graph, col_stats = st.columns([2, 1])
        
        with col_graph:
            st.subheader(f"Distribution of {data_choice}")
            fig, ax = plt.subplots(figsize=(10, 5))
            # Map 0/1 to labels for the graph
            temp_df = selected_df.copy()
            temp_df['Class'] = temp_df['LABEL'].map({0: 'Ham', 1: 'Spam'})
            sns.countplot(data=temp_df, x='Class', palette='viridis', ax=ax)
            st.pyplot(fig)
            
        with col_stats:
            st.subheader("Quick Stats")
            counts = selected_df['LABEL'].value_counts()
            st.write(f"**Total Samples:** {len(selected_df)}")
            st.write(f"**Legit (Ham):** {counts.get(0, 0)}")
            st.write(f"**Spam:** {counts.get(1, 0)}")

    except FileNotFoundError:
        st.warning("⚠️ **Dataset Not Found!**")
        st.info("Run `merged_df.to_csv('merged_data.csv', index=False)` in your notebook to enable this section.")