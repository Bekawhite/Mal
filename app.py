import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Machine Learning imports
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.svm import SVR
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

# Set page configuration
st.set_page_config(
    page_title="Malaria Cases Prediction - Kisumu County",
    page_icon="🦟",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sub-header {
        font-size: 1.5rem;
        color: #2e86ab;
        margin-bottom: 1rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .prediction-card {
        background-color: #e8f4fd;
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
        border-left: 5px solid #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

class MalariaPredictor:
    def __init__(self):
        self.data = None
        self.models = {}
        self.scalers = {}
        self.performance = {}
        
    def load_and_preprocess_data(self):
        """Load and preprocess the malaria data"""
        # Create sample data based on the provided structure
        data = []
        
        # Weekly data for Kisumu County (aggregated from sub-counties)
        weekly_cases = [
            # Format: [Suspected, Microscopy Positive, Microscopy Tested, mRDT Positive, mRDT Tested]
            [12605, 3272, 8914, 1430, 2537],    # Week 1
            [16498, 4259, 10886, 2151, 3642],   # Week 2
            [18013, 4405, 11472, 2053, 3591],   # Week 3
            [19895, 4952, 13311, 1781, 3072],   # Week 4
            [18215, 4127, 11740, 1759, 3213],   # Week 5
            [19956, 4666, 13536, 1464, 2592],   # Week 6
            [19874, 5100, 14199, 1594, 2762],   # Week 7
            [20871, 4549, 13001, 3616, 6422],   # Week 8
            [19819, 3370, 10056, 6028, 9899],   # Week 9
            [22943, 3570, 10217, 7652, 12740],  # Week 10
            [22641, 3959, 11608, 6451, 11206],  # Week 11
            [18044, 3062, 8927, 5207, 9565],    # Week 12
            [14171, 2265, 7561, 3672, 6921],    # Week 13
            [11882, 2236, 6697, 2811, 5483],    # Week 14
            [10956, 1978, 5830, 2562, 5239],    # Week 15
            [12777, 2037, 6738, 3098, 6145],    # Week 16
            [12065, 2016, 6560, 2805, 5455],    # Week 17
            [11649, 1938, 6263, 2646, 5500],    # Week 18
            [12953, 2253, 7287, 2974, 5638],    # Week 19
            [17349, 2565, 8557, 4422, 8409],    # Week 20
            [19048, 2920, 9387, 4696, 9447],    # Week 21
            [23489, 2947, 10580, 5863, 12769],  # Week 22
            [20271, 2516, 9159, 5588, 11165],   # Week 23
            [21996, 3136, 11467, 5139, 10559],  # Week 24
            [18596, 3084, 10332, 4577, 9443],   # Week 25
            [18757, 2886, 9234, 4677, 9355],    # Week 26
            [18187, 3210, 10096, 4458, 8333],   # Week 27
            [18424, 2978, 10068, 4032, 7927],   # Week 28
            [17668, 2687, 9558, 3710, 7645],    # Week 29
            [16569, 2738, 9496, 3001, 6595],    # Week 30
            [17175, 3215, 10511, 2645, 5816],   # Week 31
            [15631, 2816, 10161, 2318, 4921],   # Week 32
            [12798, 2337, 8093, 1729, 3752],    # Week 33
            [13787, 2179, 7401, 2870, 5881],    # Week 34
            [15460, 2322, 7602, 4060, 8096],    # Week 35
            [16024, 2551, 8068, 4078, 8248],    # Week 36
            [1706, 351, 1115, 175, 590]         # Week 37
        ]
        
        start_date = datetime(2024, 1, 1)
        
        for i, cases in enumerate(weekly_cases, 1):
            week_start = start_date + pd.Timedelta(weeks=i-1)
            week_end = week_start + pd.Timedelta(days=6)
            
            data.append({
                'period': f'Week {i}',
                'start_date': week_start,
                'end_date': week_end,
                'suspected_cases': cases[0],
                'microscopy_positive': cases[1],
                'microscopy_tested': cases[2],
                'mrdt_positive': cases[3],
                'mrdt_tested': cases[4],
                'week_number': i,
                'month': week_start.month,
                'total_positive': cases[1] + cases[3],
                'total_tested': cases[2] + cases[4],
                'positivity_rate': (cases[1] + cases[3]) / (cases[2] + cases[4]) if (cases[2] + cases[4]) > 0 else 0
            })
        
        self.data = pd.DataFrame(data)
        
        # Create additional features for time series
        self.data['time_index'] = range(len(self.data))
        self.data['cases_ma_3'] = self.data['suspected_cases'].rolling(window=3, min_periods=1).mean()
        self.data['cases_ma_5'] = self.data['suspected_cases'].rolling(window=5, min_periods=1).mean()
        
        return self.data
    
    def prepare_features(self, target_column='suspected_cases'):
        """Prepare features for machine learning models"""
        df = self.data.copy()
        
        # Feature engineering
        df['lag_1'] = df[target_column].shift(1)
        df['lag_2'] = df[target_column].shift(2)
        df['lag_3'] = df[target_column].shift(3)
        df['trend'] = range(len(df))
        df['seasonal_sin'] = np.sin(2 * np.pi * df['week_number'] / 52)
        df['seasonal_cos'] = np.cos(2 * np.pi * df['week_number'] / 52)
        
        # Fill NaN values created by lag features
        df = df.fillna(method='bfill')
        
        # Feature columns
        feature_columns = [
            'week_number', 'month', 'time_index', 'trend',
            'cases_ma_3', 'cases_ma_5', 'lag_1', 'lag_2', 'lag_3',
            'seasonal_sin', 'seasonal_cos'
        ]
        
        X = df[feature_columns]
        y = df[target_column]
        
        return X, y, feature_columns
    
    def train_models(self, target_column='suspected_cases'):
        """Train multiple machine learning models"""
        X, y, feature_columns = self.prepare_features(target_column)
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, shuffle=False
        )
        
        # Scale features
        self.scalers[target_column] = StandardScaler()
        X_train_scaled = self.scalers[target_column].fit_transform(X_train)
        X_test_scaled = self.scalers[target_column].transform(X_test)
        
        # Initialize models
        models = {
            'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
            'Linear Regression': LinearRegression(),
            'Support Vector Regression': SVR(kernel='rbf', C=1.0, epsilon=0.1)
        }
        
        # Train models and evaluate
        for name, model in models.items():
            if name == 'Support Vector Regression':
                model.fit(X_train_scaled, y_train)
                y_pred = model.predict(X_test_scaled)
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
            
            # Calculate metrics
            mae = mean_absolute_error(y_test, y_pred)
            mse = mean_squared_error(y_test, y_pred)
            rmse = np.sqrt(mse)
            r2 = r2_score(y_test, y_pred)
            
            self.models[name] = model
            self.performance[name] = {
                'MAE': mae,
                'MSE': mse,
                'RMSE': rmse,
                'R²': r2,
                'predictions': y_pred,
                'actual': y_test
            }
        
        return X, y, feature_columns
    
    def predict_future(self, weeks_ahead=4, target_column='suspected_cases'):
        """Predict future malaria cases"""
        X, y, feature_columns = self.prepare_features(target_column)
        
        predictions = {}
        
        for model_name, model in self.models.items():
            # Get the last known data point
            last_data = X.iloc[-1:].copy()
            
            future_predictions = []
            current_data = last_data.copy()
            
            for i in range(weeks_ahead):
                if model_name == 'Support Vector Regression':
                    # Scale the data for SVR
                    current_data_scaled = self.scalers[target_column].transform(current_data)
                    pred = model.predict(current_data_scaled)[0]
                else:
                    pred = model.predict(current_data)[0]
                
                future_predictions.append(pred)
                
                # Update features for next prediction
                if i < weeks_ahead - 1:
                    next_week = current_data.copy()
                    next_week['week_number'] = next_week['week_number'] + 1
                    next_week['time_index'] = next_week['time_index'] + 1
                    next_week['trend'] = next_week['trend'] + 1
                    next_week['month'] = (next_week['month'] + 1) % 12
                    next_week['month'] = next_week['month'].apply(lambda x: 12 if x == 0 else x)
                    
                    # Update moving averages and lags (simplified)
                    next_week['lag_1'] = pred
                    next_week['lag_2'] = current_data['lag_1'].values[0]
                    next_week['lag_3'] = current_data['lag_2'].values[0]
                    
                    # Update seasonal features
                    next_week['seasonal_sin'] = np.sin(2 * np.pi * next_week['week_number'] / 52)
                    next_week['seasonal_cos'] = np.cos(2 * np.pi * next_week['week_number'] / 52)
                    
                    current_data = next_week
            
            predictions[model_name] = future_predictions
        
        return predictions

def main():
    # Initialize the predictor
    predictor = MalariaPredictor()
    
    # Load data
    with st.spinner('Loading and preprocessing malaria data...'):
        data = predictor.load_and_preprocess_data()
    
    # Sidebar
    st.sidebar.title("🦟 Malaria Prediction Settings")
    st.sidebar.markdown("---")
    
    # Model selection
    target_column = st.sidebar.selectbox(
        "Select Target Variable",
        ['suspected_cases', 'total_positive', 'microscopy_positive', 'mrdt_positive'],
        format_func=lambda x: x.replace('_', ' ').title()
    )
    
    prediction_weeks = st.sidebar.slider(
        "Weeks to Predict Ahead",
        min_value=1,
        max_value=12,
        value=4
    )
    
    # Main content
    st.markdown('<h1 class="main-header">Malaria Cases Prediction - Kisumu County</h1>', unsafe_allow_html=True)
    
    # Tabs for different sections
    tab1, tab2, tab3, tab4 = st.tabs([
        "📊 Data Overview", 
        "🤖 Model Training", 
        "🔮 Predictions", 
        "📈 Insights"
    ])
    
    with tab1:
        st.markdown('<h2 class="sub-header">Malaria Data Overview</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.metric("Total Weeks of Data", len(data))
            st.metric("Average Suspected Cases", f"{data['suspected_cases'].mean():.0f}")
            st.metric("Average Positivity Rate", f"{data['positivity_rate'].mean()*100:.1f}%")
        
        with col2:
            st.metric("Highest Weekly Cases", data['suspected_cases'].max())
            st.metric("Lowest Weekly Cases", data['suspected_cases'].min())
            st.metric("Data Period", f"Week 1 - Week {len(data)}")
        
        # Display data
        st.subheader("Malaria Cases Data")
        st.dataframe(data[['period', 'start_date', 'suspected_cases', 'total_positive', 'positivity_rate']], 
                    use_container_width=True)
        
        # Time series plot
        st.subheader("Malaria Cases Over Time")
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(data['start_date'], data['suspected_cases'], label='Suspected Cases', linewidth=2)
        ax.plot(data['start_date'], data['total_positive'], label='Confirmed Positive', linewidth=2)
        ax.set_xlabel('Date')
        ax.set_ylabel('Number of Cases')
        ax.set_title('Malaria Cases Trend in Kisumu County')
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    with tab2:
        st.markdown('<h2 class="sub-header">Machine Learning Models</h2>', unsafe_allow_html=True)
        
        if st.button("Train Models", type="primary"):
            with st.spinner('Training machine learning models...'):
                X, y, features = predictor.train_models(target_column)
            
            st.success("Models trained successfully!")
            
            # Display model performance
            st.subheader("Model Performance Comparison")
            
            metrics_data = []
            for model_name, perf in predictor.performance.items():
                metrics_data.append({
                    'Model': model_name,
                    'MAE': perf['MAE'],
                    'RMSE': perf['RMSE'],
                    'R²': perf['R²']
                })
            
            metrics_df = pd.DataFrame(metrics_data)
            st.dataframe(metrics_df.style.format({
                'MAE': '{:.0f}',
                'RMSE': '{:.0f}',
                'R²': '{:.3f}'
            }), use_container_width=True)
            
            # Plot actual vs predicted
            st.subheader("Model Predictions vs Actual Values")
            fig, axes = plt.subplots(1, 3, figsize=(18, 5))
            
            for idx, (model_name, perf) in enumerate(predictor.performance.items()):
                axes[idx].scatter(perf['actual'], perf['predictions'], alpha=0.6)
                axes[idx].plot([perf['actual'].min(), perf['actual'].max()], 
                              [perf['actual'].min(), perf['actual'].max()], 'r--', lw=2)
                axes[idx].set_xlabel('Actual Values')
                axes[idx].set_ylabel('Predicted Values')
                axes[idx].set_title(f'{model_name}\nR² = {perf["R²"]:.3f}')
                axes[idx].grid(True, alpha=0.3)
            
            plt.tight_layout()
            st.pyplot(fig)
            
            # Feature importance for Random Forest
            if 'Random Forest' in predictor.models:
                st.subheader("Feature Importance (Random Forest)")
                rf_model = predictor.models['Random Forest']
                feature_importance = pd.DataFrame({
                    'feature': features,
                    'importance': rf_model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                fig, ax = plt.subplots(figsize=(10, 6))
                sns.barplot(data=feature_importance, x='importance', y='feature', ax=ax)
                ax.set_title('Random Forest Feature Importance')
                st.pyplot(fig)
    
    with tab3:
        st.markdown('<h2 class="sub-header">Future Predictions</h2>', unsafe_allow_html=True)
        
        if not predictor.models:
            st.warning("Please train the models first in the 'Model Training' tab.")
        else:
            # Make predictions
            with st.spinner('Generating future predictions...'):
                future_predictions = predictor.predict_future(prediction_weeks, target_column)
            
            # Display predictions
            st.subheader(f"Predicted {target_column.replace('_', ' ').title()} for Next {prediction_weeks} Weeks")
            
            # Create prediction dataframe
            last_date = data['end_date'].iloc[-1]
            prediction_dates = [last_date + pd.Timedelta(weeks=i) for i in range(1, prediction_weeks + 1)]
            
            predictions_df = pd.DataFrame({
                'Week': [f'Week {i+1}' for i in range(prediction_weeks)],
                'Start Date': prediction_dates
            })
            
            for model_name, preds in future_predictions.items():
                predictions_df[model_name] = [int(p) for p in preds]
            
            st.dataframe(predictions_df, use_container_width=True)
            
            # Plot predictions
            st.subheader("Prediction Trends")
            fig, ax = plt.subplots(figsize=(12, 6))
            
            # Plot historical data
            historical_weeks = min(8, len(data))
            plot_data = data.tail(historical_weeks)
            ax.plot(plot_data['start_date'], plot_data[target_column], 
                   'o-', label='Historical', linewidth=2, markersize=6)
            
            # Plot predictions for each model
            colors = ['red', 'green', 'blue']
            for idx, (model_name, preds) in enumerate(future_predictions.items()):
                ax.plot(prediction_dates, preds, 's-', 
                       label=f'{model_name} Prediction', 
                       color=colors[idx % len(colors)],
                       linewidth=2, markersize=6)
            
            ax.set_xlabel('Date')
            ax.set_ylabel(f"{target_column.replace('_', ' ').title()}")
            ax.set_title(f'Malaria Cases Prediction for Kisumu County')
            ax.legend()
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            st.pyplot(fig)
            
            # Display prediction summary
            st.subheader("Prediction Summary")
            col1, col2, col3 = st.columns(3)
            
            with col1:
                avg_pred = np.mean([preds[-1] for preds in future_predictions.values()])
                st.metric("Average Final Prediction", f"{avg_pred:.0f}")
            
            with col2:
                best_model = max(predictor.performance.items(), 
                               key=lambda x: x[1]['R²'])[0]
                st.metric("Best Performing Model", best_model)
            
            with col3:
                r2_score_val = predictor.performance[best_model]['R²']
                st.metric("Best Model R² Score", f"{r2_score_val:.3f}")
    
    with tab4:
        st.markdown('<h2 class="sub-header">Data Insights & Analysis</h2>', unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Positivity Rate Trend")
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.plot(data['start_date'], data['positivity_rate'] * 100, 'o-', color='orange', linewidth=2)
            ax.set_xlabel('Date')
            ax.set_ylabel('Positivity Rate (%)')
            ax.set_title('Malaria Test Positivity Rate Over Time')
            ax.grid(True, alpha=0.3)
            plt.xticks(rotation=45)
            st.pyplot(fig)
        
        with col2:
            st.subheader("Testing Methods Comparison")
            fig, ax = plt.subplots(figsize=(10, 6))
            width = 0.35
            x = np.arange(len(data))
            
            ax.bar(x - width/2, data['microscopy_positive'], width, label='Microscopy Positive', alpha=0.7)
            ax.bar(x + width/2, data['mrdt_positive'], width, label='mRDT Positive', alpha=0.7)
            ax.set_xlabel('Week Index')
            ax.set_ylabel('Positive Cases')
            ax.set_title('Positive Cases by Testing Method')
            ax.legend()
            ax.grid(True, alpha=0.3)
            st.pyplot(fig)
        
        # Seasonal analysis
        st.subheader("Seasonal Patterns")
        monthly_data = data.groupby('month').agg({
            'suspected_cases': 'mean',
            'total_positive': 'mean',
            'positivity_rate': 'mean'
        }).reset_index()
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(monthly_data['month'], monthly_data['suspected_cases'], 'o-', label='Avg Suspected Cases')
        ax.plot(monthly_data['month'], monthly_data['total_positive'], 's-', label='Avg Confirmed Positive')
        ax.set_xlabel('Month')
        ax.set_ylabel('Average Cases')
        ax.set_title('Monthly Average Malaria Cases')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_xticks(range(1, 13))
        st.pyplot(fig)
        
        # Key insights
        st.subheader("Key Insights")
        
        insights_col1, insights_col2 = st.columns(2)
        
        with insights_col1:
            st.markdown("""
            **📈 Trends Observed:**
            - Malaria cases show seasonal variations
            - Positivity rates fluctuate over time
            - Different testing methods show consistent patterns
            - Some weeks show unusually high case numbers
            """)
        
        with insights_col2:
            st.markdown("""
            **🔮 Prediction Insights:**
            - Multiple models provide consensus forecasts
            - Random Forest typically performs well for time series
            - Short-term predictions are more reliable
            - Consider seasonal factors in interpretation
            """)

if __name__ == "__main__":
    main()
