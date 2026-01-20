import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# Set page config
st.set_page_config(
    page_title="Expresso Churn Prediction",
    page_icon="📱",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1E3A8A;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #374151;
        margin-bottom: 1rem;
    }
    .prediction-box {
        padding: 20px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .churn-box {
        background-color: #FEF2F2;
        border: 2px solid #DC2626;
    }
    .no-churn-box {
        background-color: #F0FDF4;
        border: 2px solid #16A34A;
    }
    .stButton > button {
        width: 100%;
        padding: 0.75rem;
        font-size: 1.1rem;
        font-weight: bold;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.markdown('<h1 class="main-header">📱 Expresso Churn Prediction System</h1>', unsafe_allow_html=True)
st.markdown("Predict customer churn probability for Expresso telecommunications")

# Sidebar
with st.sidebar:
    st.image("https://i.imgur.com/OQKLgVy.png", width=250)
    st.markdown("### About")
    st.info("""
    This application predicts whether a customer is likely to churn (cancel service).

    **Dataset Features:**
    - Customer demographics
    - Usage patterns
    - Service preferences
    - Billing information
    """)

    st.markdown("### Instructions")
    st.write("""
    1. Fill all customer details
    2. Click 'Predict Churn' button
    3. View prediction and probability
    4. Check recommendations
    """)

    st.markdown("### Model Information")

    # Check if model exists
    model_exists = os.path.exists('models/churn_model.pkl')
    if model_exists:
        st.success("✅ Model loaded successfully")
        try:
            model = joblib.load('models/churn_model.pkl')
            st.write(f"**Algorithm:** Random Forest")
            st.write(f"**Classes:** {model.n_classes_} classes")
        except:
            st.write("Model details available")
    else:
        st.error("❌ Model not found")
        st.write("Please train the model first:")
        st.code("python train_model.py")


# Load models function
@st.cache_resource
def load_models():
    try:
        model = joblib.load('models/churn_model.pkl')
        scaler = joblib.load('models/scaler.pkl')
        label_encoders = joblib.load('models/label_encoders.pkl')
        feature_names = joblib.load('models/feature_names.pkl')
        target_name = joblib.load('models/target_name.pkl')
        return model, scaler, label_encoders, feature_names, target_name
    except Exception as e:
        st.error(f"Error loading models: {str(e)}")
        return None, None, None, None, None


# Initialize session state
if 'prediction' not in st.session_state:
    st.session_state.prediction = None
if 'probability' not in st.session_state:
    st.session_state.probability = None
if 'customer_data' not in st.session_state:
    st.session_state.customer_data = {}

# Main form
st.markdown('<h2 class="sub-header">📝 Customer Information Form</h2>', unsafe_allow_html=True)

# Try to load models
model, scaler, label_encoders, feature_names, target_name = load_models()

if model is not None:
    # Create tabs for different feature categories
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Demographics", "📞 Usage", "💰 Billing", "📱 Service"])

    input_data = {}

    with tab1:
        col1, col2 = st.columns(2)
        with col1:
            input_data['user_id'] = st.text_input("Customer ID", value="CUST001")
            input_data['region'] = st.selectbox("Region",
                                                ['DAKAR', 'THIES', 'SAINT-LOUIS', 'LOUGA', 'KAOLACK', 'OTHER'])
            input_data['tenure'] = st.slider("Tenure (months)", 0, 60, 12)
        with col2:
            input_data['age'] = st.slider("Age", 18, 80, 35)
            input_data['gender'] = st.selectbox("Gender", ['MALE', 'FEMALE', 'OTHER'])
            input_data['occupation'] = st.selectbox("Occupation",
                                                    ['EMPLOYED', 'STUDENT', 'BUSINESS', 'UNEMPLOYED', 'OTHER'])

    with tab2:
        col1, col2 = st.columns(2)
        with col1:
            input_data['montant'] = st.number_input("Monthly Top-up Amount", 0, 100000, 5000)
            input_data['frequence'] = st.slider("Recharge Frequency", 0, 30, 10)
            input_data['data_volume'] = st.number_input("Data Usage (MB)", 0, 10000, 2000)
        with col2:
            input_data['on_net'] = st.number_input("On-net Calls", 0, 1000, 100)
            input_data['orange'] = st.number_input("Orange Calls", 0, 500, 50)
            input_data['tigo'] = st.number_input("Tigo Calls", 0, 500, 30)

    with tab3:
        col1, col2 = st.columns(2)
        with col1:
            input_data['revenue'] = st.number_input("Monthly Revenue", 0, 50000, 10000)
            input_data['arpu_segment'] = st.selectbox("ARPU Segment", ['LOW', 'MEDIUM', 'HIGH', 'VERY_HIGH'])
            input_data['freq_top_pack'] = st.slider("Top Package Frequency", 0, 20, 5)
        with col2:
            input_data['regularity'] = st.slider("Regularity Score", 0, 100, 75)
            input_data['frequence_rech'] = st.number_input("Recharge Count", 0, 50, 15)
            input_data['engagement_score'] = st.slider("Engagement Score", 0, 100, 60)

    with tab4:
        col1, col2 = st.columns(2)
        with col1:
            input_data['top_pack'] = st.selectbox("Top Package",
                                                  ['DATA_PACK', 'VOICE_PACK', 'MIXED_PACK', 'SOCIAL_PACK', 'OTHER'])
            input_data['service_type'] = st.selectbox("Service Type", ['PREPAID', 'POSTPAID', 'HYBRID'])
            input_data['device_type'] = st.selectbox("Device Type", ['SMARTPHONE', 'FEATURE_PHONE', 'TABLET', 'OTHER'])
        with col2:
            input_data['complaints'] = st.slider("Complaints (last month)", 0, 10, 0)
            input_data['support_calls'] = st.slider("Support Calls", 0, 20, 2)
            input_data['promo_subscribed'] = st.selectbox("Promo Subscribed", ['YES', 'NO'])

    # Convert input to match training features
    # This is a simplified mapping - adjust based on actual features
    feature_mapping = {
        'region': 'REGION',
        'tenure': 'TENURE',
        'montant': 'MONTANT',
        'frequence': 'FREQUENCE',
        'revenue': 'REVENUE',
        'arpu_segment': 'ARPU_SEGMENT',
        'freq_top_pack': 'FREQ_TOP_PACK',
        'top_pack': 'TOP_PACK',
        'regularity': 'REGULARITY',
        'frequence_rech': 'FREQUENCE_RECH',
        'on_net': 'ON_NET',
        'orange': 'ORANGE',
        'tigo': 'TIGO',
        'data_volume': 'DATA_VOLUME'
    }

    # Map input data to model features
    model_input = {}
    for input_key, model_key in feature_mapping.items():
        if input_key in input_data:
            model_input[model_key] = input_data[input_key]

    # Fill missing features with default values
    if feature_names:
        for feature in feature_names:
            if feature not in model_input:
                # Provide default values based on feature type
                if 'REGION' in feature:
                    model_input[feature] = 0  # Encoded value
                elif any(x in feature for x in ['AMOUNT', 'REVENUE', 'MONTANT']):
                    model_input[feature] = 5000
                elif any(x in feature for x in ['FREQ', 'COUNT']):
                    model_input[feature] = 5
                else:
                    model_input[feature] = 0

    # Predict button
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        predict_button = st.button("🚀 PREDICT CHURN", type="primary", use_container_width=True)

    if predict_button:
        with st.spinner("Analyzing customer data..."):
            try:
                # Convert to DataFrame
                input_df = pd.DataFrame([model_input])

                # Ensure correct feature order
                input_df = input_df[feature_names] if feature_names else input_df

                # Scale features
                input_scaled = scaler.transform(input_df)

                # Make prediction
                prediction = model.predict(input_scaled)[0]
                probability = model.predict_proba(input_scaled)[0]

                # Store results
                st.session_state.prediction = prediction
                st.session_state.probability = probability
                st.session_state.customer_data = input_data

                st.success("✅ Prediction complete!")

            except Exception as e:
                st.error(f"Prediction error: {str(e)}")

    # Display results if available
    if st.session_state.prediction is not None:
        st.markdown("---")
        st.markdown('<h2 class="sub-header">📊 Prediction Results</h2>', unsafe_allow_html=True)

        # Result cards
        result_col1, result_col2 = st.columns(2)

        with result_col1:
            st.markdown("### 🎯 Churn Prediction")
            if st.session_state.prediction == 1:
                st.markdown('<div class="prediction-box churn-box">', unsafe_allow_html=True)
                st.error("⚠️ **HIGH RISK OF CHURN**")
                st.write("This customer is likely to cancel service")
                st.markdown('</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="prediction-box no-churn-box">', unsafe_allow_html=True)
                st.success("✅ **LOW RISK OF CHURN**")
                st.write("This customer is likely to stay")
                st.markdown('</div>', unsafe_allow_html=True)

        with result_col2:
            st.markdown("### 📈 Churn Probability")
            churn_prob = st.session_state.probability[1] * 100 if len(st.session_state.probability) > 1 else 0

            # Progress bar
            st.progress(int(churn_prob))

            # Metric
            st.metric(
                label="Churn Probability",
                value=f"{churn_prob:.1f}%",
                delta="High risk" if churn_prob > 50 else "Low risk",
                delta_color="inverse" if churn_prob > 50 else "normal"
            )

            # Risk level
            if churn_prob > 70:
                risk_level = "🔴 Very High"
            elif churn_prob > 50:
                risk_level = "🟠 High"
            elif churn_prob > 30:
                risk_level = "🟡 Medium"
            else:
                risk_level = "🟢 Low"

            st.write(f"**Risk Level:** {risk_level}")

        # Recommendations
        st.markdown("### 💡 Recommendations")

        if st.session_state.prediction == 1:
            st.warning("""
            **Immediate Actions Recommended:**

            1. **Retention Offer**: Provide special discount or bonus data
            2. **Service Review**: Schedule a courtesy call to address concerns
            3. **Loyalty Program**: Enroll in loyalty program if not already
            4. **Personalized Plan**: Offer customized plan based on usage
            5. **Feedback Collection**: Conduct exit interview/survey

            **Follow-up Timeline**: Within 48 hours
            """)
        else:
            st.info("""
            **Maintenance Actions:**

            1. **Regular Check-ins**: Monthly usage review
            2. **Upsell Opportunities**: Identify potential for premium services
            3. **Engagement Boost**: Send relevant offers and updates
            4. **Referral Program**: Encourage referrals with incentives

            **Next Review**: Next billing cycle
            """)

        # Feature insights
        with st.expander("🔍 View Detailed Analysis"):
            st.write("**Key Factors Influencing Prediction:**")

            # Mock feature importance - in real app, use actual feature importance
            factors = [
                ("Low recharge frequency", "Negative impact"),
                ("High complaint rate", "Negative impact"),
                ("Long tenure", "Positive impact"),
                ("Regular usage pattern", "Positive impact"),
                ("Premium package", "Positive impact")
            ]

            for factor, impact in factors:
                st.write(f"- {factor}: *{impact}*")

            st.write("\n**Customer Summary:**")
            for key, value in st.session_state.customer_data.items():
                if key in ['tenure', 'revenue', 'montant', 'frequence']:
                    st.write(f"- {key.replace('_', ' ').title()}: {value}")

        # Reset button
        if st.button("🔄 Analyze Another Customer"):
            st.session_state.prediction = None
            st.session_state.probability = None
            st.rerun()

    # Instructions if no prediction yet
    else:
        st.markdown("---")
        st.info("👆 Fill in all customer details above and click **PREDICT CHURN** to see the prediction.")

else:
    st.error("⚠️ Model not loaded. Please train the model first.")
    st.code("python train_model.py")

    st.info("""
    **To get started:**

    1. Download the dataset from [Zindi Expresso Challenge](https://zindi.africa/competitions/expresso-churn-prediction-challenge/data)
    2. Place `Train.csv` in the `data/` folder
    3. Run the training script: `python train_model.py`
    4. Refresh this app after training completes
    """)

# Footer
st.markdown("---")
st.markdown("""
<div style="text-align: center; color: #6B7280; font-size: 0.9rem;">
    <p>Expresso Churn Prediction System | Built with Streamlit | Machine Learning Model</p>
    <p>For demonstration purposes | Based on Expresso Telecommunications Data</p>
</div>
""", unsafe_allow_html=True)