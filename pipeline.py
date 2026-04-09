import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.figure_factory as ff
import plotly.graph_objects as go
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split, KFold, cross_val_score, GridSearchCV, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, IsolationForest
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import DBSCAN
from sklearn.feature_selection import VarianceThreshold, mutual_info_classif, mutual_info_regression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             mean_squared_error, r2_score, mean_absolute_error)
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
#  PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Wine Quality ML Pipeline",
    page_icon="🍷",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Syne:wght@700;800&display=swap');
    .main-title {
        font-family: 'Syne', sans-serif;
        font-size: 2.4rem;
        font-weight: 800;
        background: linear-gradient(90deg, #c8ff00, #ff6b35);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0;
    }
    .step-badge {
        background: rgba(200,255,0,0.1);
        border: 1px solid #c8ff00;
        border-radius: 20px;
        padding: 4px 14px;
        font-size: 0.75rem;
        color: #c8ff00;
        font-weight: 700;
        letter-spacing: 0.08em;
    }
    .metric-card {
        background: #111118;
        border: 1px solid #2a2a3d;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
    }
    div[data-testid="stTab"] { font-weight: 600; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
#  SESSION STATE
# ─────────────────────────────────────────────
defaults = {
    'data': None, 'clean_data': None, 'features': None, 'target': None,
    'X_train': None, 'X_test': None, 'y_train': None, 'y_test': None,
    'model': None, 'model_name': '', 'scaler': None,
    'problem_type': 'Classification', 'cv_scores': None,
    'train_score': None, 'test_score': None,
    'selected_features': [], 'outlier_indices': [],
    'step_done': [False]*8
}
for k, v in defaults.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────
#  HEADER
# ─────────────────────────────────────────────
st.markdown('<p class="main-title">🍷 Wine Quality ML Pipeline Dashboard</p>', unsafe_allow_html=True)
st.markdown("**Red Wine · UCI Dataset** — Complete machine learning pipeline from data to deployment")
st.divider()

# ─────────────────────────────────────────────
#  SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ⚙️ Pipeline Control")
    st.session_state.problem_type = st.selectbox("Problem Type", ["Classification", "Regression"])
    st.divider()
    st.markdown("### 📋 Steps")
    steps = ["Data Input", "EDA", "Cleaning", "Feature Selection",
             "Data Split", "Model Selection", "Training & K-Fold", "Performance"]
    for i, s in enumerate(steps):
        icon = "✅" if st.session_state.step_done[i] else "⬜"
        st.markdown(f"{icon} **{i+1}.** {s}")
    st.divider()
    st.markdown("### 📁 Dataset")
    st.info("Using: **winequality-red.csv**\n\n1599 samples · 12 features")

# ─────────────────────────────────────────────
#  TABS (Pipeline Steps)
# ─────────────────────────────────────────────
tabs = st.tabs([f"{'✅' if st.session_state.step_done[i] else '⬜'} {i+1}. {s}" for i, s in enumerate(steps)])

# ═══════════════════════════════════════════
#  TAB 1 — DATA INPUT
# ═══════════════════════════════════════════
with tabs[0]:
    st.markdown('<span class="step-badge">STEP 1</span>', unsafe_allow_html=True)
    st.markdown("## 📂 Data Input")

    uploaded = st.file_uploader("Upload CSV file", type=["csv"])
    use_default = st.checkbox("Use default winequality-red.csv", value=True)

    df = None
    if uploaded:
        sep = st.selectbox("Delimiter", [";", ",", "\t"], index=0)
        df = pd.read_csv(uploaded, sep=sep)
    elif use_default:
        try:
            df = pd.read_csv("winequality-red.csv", sep=";")
        except:
            st.error("winequality-red.csv not found. Please upload the file.")

    if df is not None:
        st.session_state.data = df
        st.session_state.clean_data = df.copy()

        target_col = st.selectbox("Select Target Feature", df.columns.tolist(), index=len(df.columns)-1)
        st.session_state.target = target_col
        feature_cols = [c for c in df.columns if c != target_col]
        st.session_state.selected_features = feature_cols

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Samples", df.shape[0])
        c2.metric("Features", df.shape[1]-1)
        c3.metric("Target", target_col)
        c4.metric("Missing Values", df.isnull().sum().sum())

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Target Distribution")
            vc = df[target_col].value_counts().sort_index()
            fig = px.bar(x=vc.index, y=vc.values, labels={'x': target_col, 'y': 'Count'},
                         color=vc.values, color_continuous_scale='YlOrRd')
            fig.update_layout(showlegend=False, plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                              font_color='#aaa', margin=dict(t=20,b=20))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### PCA — Data Shape (2D)")
            feat_sel = st.multiselect("Features for PCA", feature_cols, default=feature_cols[:6])
            if len(feat_sel) >= 2:
                scaler_pca = StandardScaler()
                X_pca = scaler_pca.fit_transform(df[feat_sel].fillna(df[feat_sel].mean()))
                pca = PCA(n_components=2)
                comps = pca.fit_transform(X_pca)
                fig2 = px.scatter(x=comps[:,0], y=comps[:,1], color=df[target_col].astype(str),
                                  labels={'x':'PC1','y':'PC2'}, color_discrete_sequence=px.colors.qualitative.Set2)
                fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                                   font_color='#aaa', margin=dict(t=20,b=20))
                st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### Data Preview")
        st.dataframe(df.head(10), use_container_width=True)
        st.session_state.step_done[0] = True

# ═══════════════════════════════════════════
#  TAB 2 — EDA
# ═══════════════════════════════════════════
with tabs[1]:
    st.markdown('<span class="step-badge">STEP 2</span>', unsafe_allow_html=True)
    st.markdown("## 📊 Exploratory Data Analysis")

    df = st.session_state.clean_data
    if df is None:
        st.warning("⚠️ Please complete Step 1 first.")
    else:
        target_col = st.session_state.target
        feature_cols = [c for c in df.columns if c != target_col]

        st.markdown("#### Descriptive Statistics")
        st.dataframe(df.describe().T.style.background_gradient(cmap='YlOrRd', axis=1), use_container_width=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Feature Distribution")
            feat = st.selectbox("Select Feature", feature_cols, key="eda_feat")
            fig = px.histogram(df, x=feat, nbins=30, color_discrete_sequence=['#c8ff00'],
                               marginal="box")
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                               font_color='#aaa', margin=dict(t=20,b=20))
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            st.markdown("#### Feature vs Target")
            feat2 = st.selectbox("Feature", feature_cols, key="eda_feat2", index=10)
            fig2 = px.box(df, x=target_col, y=feat2, color=target_col,
                          color_discrete_sequence=px.colors.qualitative.Safe)
            fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                                font_color='#aaa', margin=dict(t=20,b=20), showlegend=False)
            st.plotly_chart(fig2, use_container_width=True)

        st.markdown("#### Correlation Heatmap")
        corr = df.corr(numeric_only=True)
        fig3 = px.imshow(corr, color_continuous_scale='RdYlGn', text_auto='.2f', aspect='auto')
        fig3.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                            font_color='#aaa', margin=dict(t=20,b=20))
        st.plotly_chart(fig3, use_container_width=True)

        st.markdown("#### Pairplot (top 4 features by correlation)")
        top_feats = corr[target_col].abs().sort_values(ascending=False).index[1:5].tolist()
        fig4 = px.scatter_matrix(df, dimensions=top_feats, color=target_col,
                                  color_continuous_scale='YlOrRd')
        fig4.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                            font_color='#aaa', margin=dict(t=20,b=20))
        st.plotly_chart(fig4, use_container_width=True)
        st.session_state.step_done[1] = True

# ═══════════════════════════════════════════
#  TAB 3 — CLEANING
# ═══════════════════════════════════════════
with tabs[2]:
    st.markdown('<span class="step-badge">STEP 3</span>', unsafe_allow_html=True)
    st.markdown("## 🧹 Data Engineering & Cleaning")

    df = st.session_state.clean_data
    if df is None:
        st.warning("⚠️ Please complete Step 1 first.")
    else:
        target_col = st.session_state.target
        feature_cols = [c for c in df.columns if c != target_col]

        # Imputation
        st.markdown("#### Missing Value Imputation")
        missing = df.isnull().sum().sum()
        if missing == 0:
            st.success("✅ No missing values detected in this dataset.")
        else:
            method = st.selectbox("Imputation Method", ["mean", "median", "most_frequent"])
            if st.button("Apply Imputation"):
                imp = SimpleImputer(strategy=method)
                df[feature_cols] = imp.fit_transform(df[feature_cols])
                st.session_state.clean_data = df
                st.success(f"✅ Imputed {missing} missing values using **{method}**.")

        st.divider()

        # Outlier Detection
        st.markdown("#### Outlier Detection")
        col1, col2 = st.columns([2,1])
        with col1:
            outlier_method = st.selectbox("Detection Method",
                ["IQR Method", "Z-Score (σ=3)", "Isolation Forest", "DBSCAN"])
        with col2:
            st.markdown("<br>", unsafe_allow_html=True)
            detect_btn = st.button("🔍 Detect Outliers")

        if detect_btn or st.session_state.outlier_indices:
            outlier_idx = []
            X_num = df[feature_cols].copy()

            if outlier_method == "IQR Method":
                for f in feature_cols:
                    q1, q3 = X_num[f].quantile(0.25), X_num[f].quantile(0.75)
                    iqr = q3 - q1
                    mask = (X_num[f] < q1 - 1.5*iqr) | (X_num[f] > q3 + 1.5*iqr)
                    outlier_idx.extend(X_num[mask].index.tolist())
            elif outlier_method == "Z-Score (σ=3)":
                from scipy import stats
                z = np.abs(stats.zscore(X_num.fillna(X_num.mean())))
                outlier_idx = list(np.where((z > 3).any(axis=1))[0])
            elif outlier_method == "Isolation Forest":
                iso = IsolationForest(contamination=0.05, random_state=42)
                preds = iso.fit_predict(X_num.fillna(X_num.mean()))
                outlier_idx = list(np.where(preds == -1)[0])
            elif outlier_method == "DBSCAN":
                scaler_tmp = StandardScaler()
                X_scaled = scaler_tmp.fit_transform(X_num.fillna(X_num.mean()))
                db = DBSCAN(eps=3, min_samples=5)
                labels = db.fit_predict(X_scaled)
                outlier_idx = list(np.where(labels == -1)[0])

            outlier_idx = list(set(outlier_idx))
            st.session_state.outlier_indices = outlier_idx

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Samples", len(df))
            c2.metric("Outliers Found", len(outlier_idx), delta=f"{len(outlier_idx)/len(df)*100:.1f}%")
            c3.metric("Clean Samples", len(df) - len(outlier_idx))

            # Outlier count per feature (IQR)
            st.markdown("#### Outliers per Feature")
            out_counts = []
            for f in feature_cols:
                q1, q3 = df[f].quantile(0.25), df[f].quantile(0.75)
                iqr = q3 - q1
                cnt = ((df[f] < q1-1.5*iqr) | (df[f] > q3+1.5*iqr)).sum()
                out_counts.append({'Feature': f, 'Outliers': int(cnt)})
            out_df = pd.DataFrame(out_counts).sort_values('Outliers', ascending=False)
            fig = px.bar(out_df, x='Feature', y='Outliers', color='Outliers',
                         color_continuous_scale='Reds')
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                               font_color='#aaa', margin=dict(t=10,b=10))
            st.plotly_chart(fig, use_container_width=True)

            if len(outlier_idx) > 0:
                st.warning(f"⚠️ {len(outlier_idx)} outliers detected. What would you like to do?")
                col_a, col_b = st.columns(2)
                if col_a.button("🗑️ Remove Outliers"):
                    st.session_state.clean_data = df.drop(index=outlier_idx).reset_index(drop=True)
                    st.session_state.outlier_indices = []
                    st.success(f"✅ Removed {len(outlier_idx)} outliers. Dataset now has {len(st.session_state.clean_data)} samples.")
                    st.session_state.step_done[2] = True
                if col_b.button("✅ Keep & Continue"):
                    st.info("Keeping all data. Proceeding to next step.")
                    st.session_state.step_done[2] = True
            else:
                st.success("✅ No outliers found with this method.")
                st.session_state.step_done[2] = True

# ═══════════════════════════════════════════
#  TAB 4 — FEATURE SELECTION
# ═══════════════════════════════════════════
with tabs[3]:
    st.markdown('<span class="step-badge">STEP 4</span>', unsafe_allow_html=True)
    st.markdown("## 🎯 Feature Selection")

    df = st.session_state.clean_data
    if df is None:
        st.warning("⚠️ Please complete Step 1 first.")
    else:
        target_col = st.session_state.target
        feature_cols = [c for c in df.columns if c != target_col]
        X = df[feature_cols].fillna(df[feature_cols].mean())
        y = df[target_col]

        method = st.radio("Selection Method", ["Correlation", "Variance Threshold", "Information Gain"],
                          horizontal=True)

        scores = {}
        if method == "Correlation":
            for f in feature_cols:
                scores[f] = abs(X[f].corr(y))
        elif method == "Variance Threshold":
            for f in feature_cols:
                scores[f] = X[f].var()
        elif method == "Information Gain":
            if st.session_state.problem_type == "Classification":
                ig = mutual_info_classif(X, y, random_state=42)
            else:
                ig = mutual_info_regression(X, y, random_state=42)
            scores = dict(zip(feature_cols, ig))

        score_df = pd.DataFrame({'Feature': list(scores.keys()), 'Score': list(scores.values())})
        score_df = score_df.sort_values('Score', ascending=False)

        st.markdown("#### Feature Importance Scores")
        fig = px.bar(score_df, x='Score', y='Feature', orientation='h',
                     color='Score', color_continuous_scale='YlGn')
        fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                           font_color='#aaa', margin=dict(t=10,b=10), yaxis={'categoryorder':'total ascending'})
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("#### Select Features")
        threshold = st.slider("Minimum Score Threshold", 0.0, float(score_df['Score'].max()), 0.0, 0.01)
        recommended = score_df[score_df['Score'] >= threshold]['Feature'].tolist()

        selected = st.multiselect("Selected Features", feature_cols,
                                   default=recommended if recommended else feature_cols)

        if st.button("✅ Confirm Feature Selection"):
            st.session_state.selected_features = selected
            st.success(f"✅ {len(selected)} features selected: {', '.join(selected)}")
            st.session_state.step_done[3] = True

# ═══════════════════════════════════════════
#  TAB 5 — DATA SPLIT
# ═══════════════════════════════════════════
with tabs[4]:
    st.markdown('<span class="step-badge">STEP 5</span>', unsafe_allow_html=True)
    st.markdown("## ✂️ Data Split")

    df = st.session_state.clean_data
    if df is None:
        st.warning("⚠️ Please complete Step 1 first.")
    else:
        target_col = st.session_state.target
        selected_features = st.session_state.selected_features or [c for c in df.columns if c != target_col]

        test_size = st.slider("Test Set Size (%)", 10, 40, 20, 5)
        random_state = st.number_input("Random State", value=42, step=1)
        stratify_opt = st.checkbox("Stratify Split (Classification)", value=True)

        X = df[selected_features].fillna(df[selected_features].mean())
        y = df[target_col]

        c1, c2, c3 = st.columns(3)
        c1.metric("Total Samples", len(df))
        c2.metric("Training Samples", int(len(df)*(1-test_size/100)))
        c3.metric("Test Samples", int(len(df)*(test_size/100)))

        if st.button("✅ Apply Split"):
            try:
                strat = y if (stratify_opt and st.session_state.problem_type == "Classification") else None
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=test_size/100, random_state=int(random_state), stratify=strat)
                scaler = StandardScaler()
                X_train_s = scaler.fit_transform(X_train)
                X_test_s = scaler.transform(X_test)
                st.session_state.X_train = X_train_s
                st.session_state.X_test = X_test_s
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                st.session_state.scaler = scaler
                st.success(f"✅ Split complete! Train: {len(X_train)} | Test: {len(X_test)}")
                st.session_state.step_done[4] = True

                col1, col2 = st.columns(2)
                with col1:
                    train_dist = y_train.value_counts().sort_index()
                    fig = px.bar(x=train_dist.index, y=train_dist.values,
                                 title="Train Set Distribution", color_discrete_sequence=['#c8ff00'])
                    fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#aaa')
                    st.plotly_chart(fig, use_container_width=True)
                with col2:
                    test_dist = y_test.value_counts().sort_index()
                    fig2 = px.bar(x=test_dist.index, y=test_dist.values,
                                  title="Test Set Distribution", color_discrete_sequence=['#ff6b35'])
                    fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#aaa')
                    st.plotly_chart(fig2, use_container_width=True)
            except Exception as e:
                st.error(f"Split error: {e}")

# ═══════════════════════════════════════════
#  TAB 6 — MODEL SELECTION
# ═══════════════════════════════════════════
with tabs[5]:
    st.markdown('<span class="step-badge">STEP 6</span>', unsafe_allow_html=True)
    st.markdown("## 🤖 Model Selection")

    pt = st.session_state.problem_type

    if pt == "Classification":
        model_choice = st.selectbox("Select Model", [
            "Random Forest Classifier",
            "Support Vector Machine (SVM)",
            "K-Nearest Neighbors (KNN)",
            "Logistic Regression"
        ])
    else:
        model_choice = st.selectbox("Select Model", [
            "Random Forest Regressor",
            "Support Vector Regressor (SVR)",
            "Linear Regression",
            "Ridge Regression"
        ])

    st.markdown("#### Hyperparameters")

    model = None
    if model_choice == "Random Forest Classifier":
        n = st.slider("N Estimators", 10, 300, 100, 10)
        md = st.slider("Max Depth", 1, 30, 10)
        model = RandomForestClassifier(n_estimators=n, max_depth=md, random_state=42)

    elif model_choice == "Support Vector Machine (SVM)":
        kernel = st.selectbox("Kernel", ["rbf", "linear", "poly", "sigmoid"])
        C = st.slider("C (Regularization)", 0.01, 20.0, 1.0, 0.1)
        model = SVC(kernel=kernel, C=C, random_state=42)

    elif model_choice == "K-Nearest Neighbors (KNN)":
        k = st.slider("K (Neighbors)", 1, 30, 5)
        metric = st.selectbox("Distance Metric", ["euclidean", "manhattan", "minkowski"])
        model = KNeighborsClassifier(n_neighbors=k, metric=metric)

    elif model_choice == "Logistic Regression":
        C = st.slider("C (Regularization)", 0.01, 20.0, 1.0, 0.1)
        model = LogisticRegression(C=C, max_iter=1000, random_state=42)

    elif model_choice == "Random Forest Regressor":
        n = st.slider("N Estimators", 10, 300, 100, 10)
        md = st.slider("Max Depth", 1, 30, 10)
        model = RandomForestRegressor(n_estimators=n, max_depth=md, random_state=42)

    elif model_choice == "Support Vector Regressor (SVR)":
        kernel = st.selectbox("Kernel", ["rbf", "linear", "poly"])
        C = st.slider("C", 0.01, 20.0, 1.0, 0.1)
        model = SVR(kernel=kernel, C=C)

    elif model_choice == "Linear Regression":
        model = LinearRegression()

    elif model_choice == "Ridge Regression":
        alpha = st.slider("Alpha", 0.01, 10.0, 1.0, 0.1)
        model = Ridge(alpha=alpha)

    if st.button("✅ Confirm Model"):
        st.session_state.model = model
        st.session_state.model_name = model_choice
        st.success(f"✅ Selected: **{model_choice}**")
        st.session_state.step_done[5] = True

# ═══════════════════════════════════════════
#  TAB 7 — TRAINING & K-FOLD
# ═══════════════════════════════════════════
with tabs[6]:
    st.markdown('<span class="step-badge">STEP 7</span>', unsafe_allow_html=True)
    st.markdown("## 🏋️ Model Training & K-Fold Validation")

    if st.session_state.X_train is None:
        st.warning("⚠️ Please complete Steps 1–5 first.")
    elif st.session_state.model is None:
        st.warning("⚠️ Please select a model in Step 6 first.")
    else:
        k_val = st.number_input("Number of Folds (K)", min_value=2, max_value=20, value=5, step=1)
        scoring = 'accuracy' if st.session_state.problem_type == "Classification" else 'r2'

        if st.button("▶️ Run Training & Cross-Validation"):
            with st.spinner("Training model..."):
                model = st.session_state.model
                X_train = st.session_state.X_train
                y_train = st.session_state.y_train
                X_test = st.session_state.X_test
                y_test = st.session_state.y_test

                # K-Fold CV
                kf = KFold(n_splits=int(k_val), shuffle=True, random_state=42)
                cv_scores = cross_val_score(model, X_train, y_train, cv=kf, scoring=scoring)
                st.session_state.cv_scores = cv_scores

                # Final fit
                model.fit(X_train, y_train)
                st.session_state.model = model

                if st.session_state.problem_type == "Classification":
                    train_score = accuracy_score(y_train, model.predict(X_train))
                    test_score = accuracy_score(y_test, model.predict(X_test))
                else:
                    train_score = r2_score(y_train, model.predict(X_train))
                    test_score = r2_score(y_test, model.predict(X_test))

                st.session_state.train_score = train_score
                st.session_state.test_score = test_score
                st.session_state.step_done[6] = True

            c1, c2, c3 = st.columns(3)
            c1.metric("Mean CV Score", f"{cv_scores.mean():.4f}")
            c2.metric("Std Dev", f"±{cv_scores.std():.4f}")
            c3.metric("Best Fold", f"{cv_scores.max():.4f}")

            st.markdown("#### K-Fold Scores per Fold")
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=[f"Fold {i+1}" for i in range(len(cv_scores))],
                y=cv_scores,
                marker_color='rgba(200,255,0,0.8)',
                name='Fold Score'
            ))
            fig.add_hline(y=cv_scores.mean(), line_dash="dash",
                          line_color="#ff6b35", annotation_text=f"Mean={cv_scores.mean():.4f}")
            fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                               font_color='#aaa', margin=dict(t=20,b=20))
            st.plotly_chart(fig, use_container_width=True)

            # Feature importance (if RF)
            if hasattr(model, 'feature_importances_'):
                st.markdown("#### Feature Importances")
                feat_names = st.session_state.selected_features or []
                if feat_names:
                    imp_df = pd.DataFrame({'Feature': feat_names, 'Importance': model.feature_importances_})
                    imp_df = imp_df.sort_values('Importance', ascending=False)
                    fig2 = px.bar(imp_df, x='Importance', y='Feature', orientation='h',
                                  color='Importance', color_continuous_scale='YlGn')
                    fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)',
                                       font_color='#aaa', yaxis={'categoryorder':'total ascending'})
                    st.plotly_chart(fig2, use_container_width=True)

# ═══════════════════════════════════════════
#  TAB 8 — PERFORMANCE METRICS
# ═══════════════════════════════════════════
with tabs[7]:
    st.markdown('<span class="step-badge">STEP 8</span>', unsafe_allow_html=True)
    st.markdown("## 📈 Performance Metrics")

    if st.session_state.test_score is None:
        st.warning("⚠️ Please complete Steps 1–7 first.")
    else:
        model = st.session_state.model
        X_test = st.session_state.X_test
        y_test = st.session_state.y_test
        X_train = st.session_state.X_train
        y_train = st.session_state.y_train
        train_score = st.session_state.train_score
        test_score = st.session_state.test_score
        y_pred = model.predict(X_test)

        # Hero metrics
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Train Score", f"{train_score:.4f}")
        c2.metric("Test Score", f"{test_score:.4f}")
        gap = train_score - test_score
        fit_status = "Overfitting" if gap > 0.15 else ("Underfitting" if test_score < 0.5 else "Good Fit ✅")
        c3.metric("Train-Test Gap", f"{gap:.4f}", delta=fit_status)
        if st.session_state.cv_scores is not None:
            c4.metric("CV Mean Score", f"{st.session_state.cv_scores.mean():.4f}")

        st.divider()

        if st.session_state.problem_type == "Classification":
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Classification Report")
                report = classification_report(y_test, y_pred, output_dict=True)
                report_df = pd.DataFrame(report).T.drop(['accuracy'], errors='ignore')
                st.dataframe(report_df.style.background_gradient(cmap='YlGn', subset=['f1-score','precision','recall']),
                             use_container_width=True)

            with col2:
                st.markdown("#### Confusion Matrix")
                cm = confusion_matrix(y_test, y_pred)
                labels = sorted(y_test.unique())
                fig = px.imshow(cm, text_auto=True, x=[str(l) for l in labels],
                                y=[str(l) for l in labels],
                                color_continuous_scale='YlOrRd',
                                labels=dict(x="Predicted", y="Actual"))
                fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#aaa')
                st.plotly_chart(fig, use_container_width=True)

        else:
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("#### Regression Metrics")
                mae = mean_absolute_error(y_test, y_pred)
                rmse = np.sqrt(mean_squared_error(y_test, y_pred))
                r2 = r2_score(y_test, y_pred)
                st.metric("MAE", f"{mae:.4f}")
                st.metric("RMSE", f"{rmse:.4f}")
                st.metric("R² Score", f"{r2:.4f}")

            with col2:
                st.markdown("#### Actual vs Predicted")
                fig = px.scatter(x=y_test, y=y_pred, labels={'x':'Actual','y':'Predicted'},
                                 trendline='ols', color_discrete_sequence=['#c8ff00'])
                fig.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font_color='#aaa')
                st.plotly_chart(fig, use_container_width=True)

        st.divider()
        st.markdown("#### ⚙️ Hyperparameter Tuning")
        tune_method = st.radio("Tuning Strategy", ["Grid Search", "Random Search"], horizontal=True)
        if st.button("🔧 Run Tuning"):
            with st.spinner("Running hyperparameter search..."):
                if st.session_state.model_name in ["Random Forest Classifier","Random Forest Regressor"]:
                    param_grid = {'n_estimators':[50,100,200], 'max_depth':[5,10,None], 'min_samples_split':[2,5,10]}
                elif "SVM" in st.session_state.model_name or "SVR" in st.session_state.model_name:
                    param_grid = {'C':[0.1,1,10,100], 'kernel':['rbf','linear']}
                elif "KNN" in st.session_state.model_name:
                    param_grid = {'n_neighbors':[3,5,7,11,15], 'metric':['euclidean','manhattan']}
                elif "Ridge" in st.session_state.model_name:
                    param_grid = {'alpha':[0.1,1.0,5.0,10.0]}
                else:
                    param_grid = {'fit_intercept':[True,False]}

                scorer = 'accuracy' if st.session_state.problem_type == "Classification" else 'r2'
                if tune_method == "Grid Search":
                    searcher = GridSearchCV(model, param_grid, cv=5, scoring=scorer, n_jobs=-1)
                else:
                    searcher = RandomizedSearchCV(model, param_grid, n_iter=10, cv=5, scoring=scorer, random_state=42, n_jobs=-1)

                searcher.fit(X_train, y_train)
                best_model = searcher.best_estimator_
                best_score_tuned = searcher.best_score_

                col1, col2 = st.columns(2)
                col1.metric("Before Tuning", f"{test_score:.4f}")
                tuned_test = (accuracy_score if st.session_state.problem_type=="Classification" else r2_score)(y_test, best_model.predict(X_test))
                col2.metric("After Tuning", f"{tuned_test:.4f}", delta=f"{tuned_test-test_score:+.4f}")

                st.markdown("**Best Parameters:**")
                st.json(searcher.best_params_)
                st.session_state.step_done[7] = True

        st.divider()
        st.markdown("#### 🎉 Pipeline Complete!")
        st.success("You have successfully run all 8 pipeline steps. Deploy your app on Streamlit Cloud by pushing this file to GitHub!")
        st.code("streamlit run pipeline.py", language="bash")
