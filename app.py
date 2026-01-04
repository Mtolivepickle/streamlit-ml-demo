import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score
import tensorflow as tf
from tensorflow import keras
from transformers import pipeline
import torch
import torchvision.transforms as transforms
from torchvision import models
from PIL import Image
import urllib.request
import seaborn as sns

st.set_page_config(page_title="ML & Data Science Demo", layout="wide")

st.title("ML & Data Science Demo App")
st.write("Interactive demos of Streamlit, scikit-learn, TensorFlow, PyTorch, Transformers, and Seaborn")

# Create tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "Overview",
    "ML Models",
    "Neural Networks",
    "NLP",
    "Image Classification",
    "Data Visualization"
])

# ==================== TAB 1: OVERVIEW ====================
with tab1:
    st.header("Streamlit Basics")

    st.sidebar.header("Overview Settings")
    num_points = st.sidebar.slider("Number of data points", 10, 500, 100, key="ov_pts")
    chart_type = st.sidebar.selectbox("Chart type", ["Line", "Bar", "Scatter"], key="ov_chart")

    np.random.seed(42)
    df = pd.DataFrame({
        "x": range(num_points),
        "y": np.cumsum(np.random.randn(num_points)),
        "category": np.random.choice(["A", "B", "C"], num_points)
    })

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Data Preview")
        st.dataframe(df.head(10))
        st.subheader("Statistics")
        st.write(df.describe())

    with col2:
        st.subheader("Visualization")
        fig, ax = plt.subplots(figsize=(8, 5))
        if chart_type == "Line":
            ax.plot(df["x"], df["y"])
        elif chart_type == "Bar":
            ax.bar(df["x"][:20], df["y"][:20])
        else:
            colors = df["category"].map({"A": "red", "B": "blue", "C": "green"})
            ax.scatter(df["x"], df["y"], c=colors, alpha=0.6)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        st.pyplot(fig)

    st.subheader("Interactive Input")
    user_name = st.text_input("Enter your name", key="ov_name")
    if user_name:
        st.success(f"Hello, {user_name}!")

    st.subheader("Metrics")
    m1, m2, m3 = st.columns(3)
    m1.metric("Mean", f"{df['y'].mean():.2f}", f"{df['y'].std():.2f}")
    m2.metric("Max", f"{df['y'].max():.2f}")
    m3.metric("Min", f"{df['y'].min():.2f}")

# ==================== TAB 2: ML MODELS ====================
with tab2:
    st.header("Machine Learning Demo (scikit-learn)")

    ml_col1, ml_col2 = st.columns(2)

    with ml_col1:
        st.subheader("Model Configuration")
        num_samples = st.slider("Number of samples", 50, 500, 200, key="ml_samp")
        noise_level = st.slider("Noise level", 0, 100, 25, key="ml_noise")
        option = st.selectbox("Choose a model", ["Linear Regression", "Decision Tree", "Random Forest"], key="ml_mod")

    with ml_col2:
        st.subheader("Model Parameters")
        if option == "Decision Tree":
            max_depth = st.slider("Max depth", 1, 20, 5, key="ml_dep")
        elif option == "Random Forest":
            n_estimators = st.slider("Number of trees", 10, 200, 100, key="ml_est")
            max_depth_rf = st.slider("Max depth", 1, 20, 5, key="ml_deprf")

    np.random.seed(42)
    X = np.linspace(0, 10, num_samples).reshape(-1, 1)
    y_true = 3 * X.squeeze() + 2 + np.sin(X.squeeze() * 2) * 5
    y = y_true + np.random.randn(num_samples) * (noise_level / 10)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    if option == "Linear Regression":
        model = LinearRegression()
    elif option == "Decision Tree":
        model = DecisionTreeRegressor(max_depth=max_depth, random_state=42)
    else:
        model = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth_rf, random_state=42)

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    st.subheader("Model Performance")
    p1, p2, p3 = st.columns(3)
    p1.metric("R² Score", f"{r2:.4f}")
    p2.metric("MSE", f"{mse:.4f}")
    p3.metric("RMSE", f"{np.sqrt(mse):.4f}")

    st.subheader("Predictions vs Actual")
    fig2, ax2 = plt.subplots(figsize=(10, 5))
    ax2.scatter(X_train, y_train, alpha=0.5, label="Training", color="blue")
    ax2.scatter(X_test, y_test, alpha=0.7, label="Test", color="green")
    X_line = np.linspace(0, 10, 100).reshape(-1, 1)
    ax2.plot(X_line, model.predict(X_line), color="red", linewidth=2, label="Prediction")
    ax2.legend()
    ax2.set_title(f"{option} - R²: {r2:.4f}")
    st.pyplot(fig2)

# ==================== TAB 3: NEURAL NETWORKS ====================
with tab3:
    st.header("Neural Network Demo (TensorFlow)")

    nn_col1, nn_col2 = st.columns(2)

    with nn_col1:
        st.subheader("Network Configuration")
        nn_samples = st.slider("Training samples", 100, 1000, 300, key="nn_samp")
        nn_epochs = st.slider("Epochs", 10, 200, 50, key="nn_ep")
        nn_noise = st.slider("Noise", 0, 50, 10, key="nn_ns")

    with nn_col2:
        st.subheader("Architecture")
        hidden_layers = st.slider("Hidden layers", 1, 4, 2, key="nn_hl")
        neurons = st.slider("Neurons/layer", 8, 128, 32, key="nn_neu")
        activation = st.selectbox("Activation", ["relu", "tanh", "sigmoid"], key="nn_act")

    np.random.seed(123)
    X_nn = np.linspace(-3, 3, nn_samples).reshape(-1, 1)
    y_nn = np.sin(X_nn.squeeze()) * 3 + X_nn.squeeze() ** 2 + np.random.randn(nn_samples) * (nn_noise / 10)

    X_nn_norm = (X_nn - X_nn.mean()) / X_nn.std()
    y_nn_norm = (y_nn - y_nn.mean()) / y_nn.std()

    X_nn_train, X_nn_test, y_nn_train, y_nn_test = train_test_split(X_nn_norm, y_nn_norm, test_size=0.2, random_state=42)

    @st.cache_resource
    def build_nn(_X, _y, layers, units, act, epochs):
        tf.random.set_seed(42)
        m = keras.Sequential([keras.layers.Input(shape=(1,))])
        for _ in range(layers):
            m.add(keras.layers.Dense(units, activation=act))
        m.add(keras.layers.Dense(1))
        m.compile(optimizer=keras.optimizers.Adam(0.01), loss='mse')
        h = m.fit(_X, _y, epochs=epochs, validation_split=0.2, verbose=0)
        return m, h

    if st.button("Train Neural Network", key="nn_btn"):
        with st.spinner("Training..."):
            nn_model, history = build_nn(X_nn_train, y_nn_train, hidden_layers, neurons, activation, nn_epochs)

        y_nn_pred = nn_model.predict(X_nn_test, verbose=0).squeeze()
        nn_r2 = r2_score(y_nn_test, y_nn_pred)

        r1, r2_col, r3 = st.columns(3)
        r1.metric("R²", f"{nn_r2:.4f}")
        r2_col.metric("MSE", f"{mean_squared_error(y_nn_test, y_nn_pred):.4f}")
        r3.metric("Final Loss", f"{history.history['loss'][-1]:.4f}")

        fig3, (ax3a, ax3b) = plt.subplots(1, 2, figsize=(12, 4))
        ax3a.plot(history.history['loss'], label='Train')
        ax3a.plot(history.history['val_loss'], label='Val')
        ax3a.set_title('Loss')
        ax3a.legend()

        X_plot = np.linspace(-3, 3, 200).reshape(-1, 1)
        X_plot_n = (X_plot - X_nn.mean()) / X_nn.std()
        ax3b.scatter(X_nn_norm, y_nn_norm, alpha=0.3, s=10)
        ax3b.plot(X_plot_n, nn_model.predict(X_plot_n, verbose=0), color='red', linewidth=2)
        ax3b.set_title(f'Fit - R²: {nn_r2:.4f}')
        st.pyplot(fig3)

        with st.expander("Model Summary"):
            summary = []
            nn_model.summary(print_fn=lambda x: summary.append(x))
            st.code('\n'.join(summary))
    else:
        st.info("Click 'Train Neural Network' to start")

# ==================== TAB 4: NLP ====================
with tab4:
    st.header("NLP Demo (Transformers)")

    nlp_task = st.selectbox("Select Task", ["Sentiment Analysis", "Text Generation", "Summarization", "Question Answering"], key="nlp_t")

    @st.cache_resource
    def load_nlp(task):
        if task == "Sentiment Analysis":
            return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")
        elif task == "Text Generation":
            return pipeline("text-generation", model="distilgpt2")
        elif task == "Summarization":
            return pipeline("summarization", model="smaruj/paraphrase-t5-small-english")
        else:
            return pipeline("question-answering", model="distilbert-base-cased-distilled-squad")

    if nlp_task == "Sentiment Analysis":
        samples = ["I love this!", "This is terrible.", "It's okay.", "Custom..."]
        sel = st.selectbox("Sample", samples, key="sa_sel")
        text = st.text_area("Text", sel if sel != "Custom..." else "", key="sa_txt") if sel == "Custom..." else sel

        if st.button("Analyze", key="sa_btn"):
            with st.spinner("Analyzing..."):
                res = load_nlp("Sentiment Analysis")(text)[0]
            c1, c2 = st.columns(2)
            c1.metric("Sentiment", res['label'])
            c2.metric("Confidence", f"{res['score']:.2%}")

    elif nlp_task == "Text Generation":
        prompt = st.text_input("Prompt", "Once upon a time", key="tg_p")
        max_len = st.slider("Max length", 20, 150, 50, key="tg_len")

        if st.button("Generate", key="tg_btn"):
            with st.spinner("Generating..."):
                res = load_nlp("Text Generation")(prompt, max_length=max_len)
            st.write(res[0]['generated_text'])

    elif nlp_task == "Summarization":
        article = st.text_area("Text", "AI has transformed how we live and work. Machine learning enables computers to learn from data.", height=150, key="sum_txt")

        if st.button("Summarize", key="sum_btn"):
            with st.spinner("Summarizing..."):
                res = load_nlp("Summarization")(article, min_length=20, max_length=80)
            st.success(res[0]['summary_text'])

    else:
        context = st.text_area("Context", "The Eiffel Tower is 330 metres tall, located in Paris, France.", height=100, key="qa_ctx")
        question = st.text_input("Question", "How tall is the Eiffel Tower?", key="qa_q")

        if st.button("Answer", key="qa_btn"):
            with st.spinner("Finding answer..."):
                res = load_nlp("Question Answering")(question=question, context=context)
            st.success(res['answer'])
            st.caption(f"Confidence: {res['score']:.2%}")

# ==================== TAB 5: IMAGE CLASSIFICATION ====================
with tab5:
    st.header("Image Classification (PyTorch)")

    @st.cache_resource
    def load_labels():
        try:
            with urllib.request.urlopen("https://raw.githubusercontent.com/pytorch/hub/master/imagenet_classes.txt", timeout=10) as r:
                return [s.strip().decode('utf-8') for s in r.readlines()]
        except:
            return [f"Class {i}" for i in range(1000)]

    @st.cache_resource
    def load_model(name):
        if name == "ResNet-18":
            m = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        elif name == "ResNet-50":
            m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        elif name == "MobileNetV3":
            m = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)
        else:
            m = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.IMAGENET1K_V1)
        m.eval()
        return m

    def preprocess(img):
        t = transforms.Compose([
            transforms.Resize(256), transforms.CenterCrop(224), transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        return t(img).unsqueeze(0)

    ic1, ic2 = st.columns(2)
    with ic1:
        model_name = st.selectbox("Model", ["ResNet-18", "ResNet-50", "MobileNetV3", "EfficientNet-B0"], key="img_m")
        top_k = st.slider("Top K", 1, 10, 5, key="img_k")

    with ic2:
        input_type = st.radio("Input", ["Upload", "Sample"], key="img_in")

    samples = {
        "Dog": "https://upload.wikimedia.org/wikipedia/commons/thumb/2/26/YellowLabradorLooking_new.jpg/1200px-YellowLabradorLooking_new.jpg",
        "Cat": "https://upload.wikimedia.org/wikipedia/commons/thumb/3/3a/Cat03.jpg/1200px-Cat03.jpg"
    }

    image = None
    if input_type == "Upload":
        f = st.file_uploader("Upload image", type=["jpg", "jpeg", "png"], key="img_up")
        if f:
            image = Image.open(f).convert("RGB")
    else:
        choice = st.selectbox("Sample", list(samples.keys()), key="img_samp")
        if st.button("Load", key="img_load"):
            try:
                with urllib.request.urlopen(samples[choice], timeout=10) as r:
                    image = Image.open(r).convert("RGB")
            except Exception as e:
                st.error(str(e))

    if image:
        d1, d2 = st.columns(2)
        with d1:
            st.image(image, use_container_width=True)

        with d2:
            if st.button("Classify", key="img_cls"):
                with st.spinner("Classifying..."):
                    m = load_model(model_name)
                    cats = load_labels()
                    inp = preprocess(image)
                    with torch.no_grad():
                        probs = torch.nn.functional.softmax(m(inp)[0], dim=0)
                    top_p, top_i = torch.topk(probs, top_k)

                for i, (p, idx) in enumerate(zip(top_p, top_i)):
                    st.write(f"**{i+1}. {cats[idx.item()]}** - {p.item():.2%}")

# ==================== TAB 6: DATA VISUALIZATION ====================
with tab6:
    st.header("Data Visualization (Seaborn)")

    @st.cache_data
    def load_sns(name):
        return sns.load_dataset(name)

    ds_col, pt_col = st.columns(2)
    with ds_col:
        dataset = st.selectbox("Dataset", ["tips", "iris", "titanic", "penguins", "diamonds"], key="sns_ds")
    with pt_col:
        plot = st.selectbox("Plot", ["Scatter", "Box", "Violin", "Histogram", "Heatmap", "Pair Plot", "Bar", "KDE"], key="sns_pt")

    df_sns = load_sns(dataset)
    num_cols = df_sns.select_dtypes(include=[np.number]).columns.tolist()
    cat_cols = df_sns.select_dtypes(include=['object', 'category']).columns.tolist()

    with st.expander("Data Preview"):
        st.dataframe(df_sns.head(10))

    sns.set_theme(style="whitegrid")

    if plot == "Scatter":
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X", num_cols, key="sc_x")
        y = c2.selectbox("Y", num_cols, index=min(1, len(num_cols)-1), key="sc_y")
        hue = c3.selectbox("Hue", ["None"] + cat_cols, key="sc_h")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.scatterplot(data=df_sns, x=x, y=y, hue=None if hue == "None" else hue, ax=ax)
        st.pyplot(fig)

    elif plot == "Box":
        c1, c2 = st.columns(2)
        y = c1.selectbox("Variable", num_cols, key="bx_y")
        x = c2.selectbox("Group", ["None"] + cat_cols, key="bx_x")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.boxplot(data=df_sns, y=y, x=None if x == "None" else x, ax=ax, palette="Set2")
        st.pyplot(fig)

    elif plot == "Violin":
        c1, c2 = st.columns(2)
        y = c1.selectbox("Variable", num_cols, key="vn_y")
        x = c2.selectbox("Group", ["None"] + cat_cols, key="vn_x")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.violinplot(data=df_sns, y=y, x=None if x == "None" else x, ax=ax, palette="muted")
        st.pyplot(fig)

    elif plot == "Histogram":
        c1, c2 = st.columns(2)
        var = c1.selectbox("Variable", num_cols, key="hs_v")
        hue = c2.selectbox("Hue", ["None"] + cat_cols, key="hs_h")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.histplot(data=df_sns, x=var, hue=None if hue == "None" else hue, ax=ax, kde=True)
        st.pyplot(fig)

    elif plot == "Heatmap":
        if len(num_cols) >= 2:
            fig, ax = plt.subplots(figsize=(10, 8))
            sns.heatmap(df_sns[num_cols].corr(), annot=True, cmap="coolwarm", ax=ax, fmt=".2f")
            st.pyplot(fig)

    elif plot == "Pair Plot":
        hue = st.selectbox("Hue", ["None"] + cat_cols, key="pp_h")
        if st.button("Generate", key="pp_btn"):
            with st.spinner("Generating..."):
                fig = sns.pairplot(df_sns[num_cols[:4] + ([hue] if hue != "None" else [])].dropna(),
                                   hue=None if hue == "None" else hue, diag_kind="kde")
                st.pyplot(fig)

    elif plot == "Bar":
        c1, c2 = st.columns(2)
        x = c1.selectbox("Category", cat_cols if cat_cols else ["None"], key="br_x")
        y = c2.selectbox("Value", num_cols, key="br_y")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.barplot(data=df_sns, x=x, y=y, ax=ax, palette="viridis", errorbar=None)
        plt.xticks(rotation=45)
        st.pyplot(fig)

    elif plot == "KDE":
        c1, c2 = st.columns(2)
        var = c1.selectbox("Variable", num_cols, key="kd_v")
        hue = c2.selectbox("Hue", ["None"] + cat_cols, key="kd_h")
        fig, ax = plt.subplots(figsize=(10, 6))
        sns.kdeplot(data=df_sns, x=var, hue=None if hue == "None" else hue, ax=ax, fill=True)
        st.pyplot(fig)
