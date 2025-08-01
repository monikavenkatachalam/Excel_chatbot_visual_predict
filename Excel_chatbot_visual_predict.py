import os
import re
import time
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import plotly.subplots as sp
from sqlalchemy import create_engine, text, inspect, exc
import google.generativeai as genai
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import warnings
import streamlit as st
from streamlit_plotly_events import plotly_events
warnings.filterwarnings('ignore')

# Configure Streamlit app
st.set_page_config(page_title="📊 ACORN Data Assistant", layout="wide", page_icon="📊")
st.title("📊 ACORN Data Intelligence Assistant")
st.markdown("""
<style>
    .stChatFloatingInputContainer {
        bottom: 20px;
    }
    .stPlotlyChart {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    [data-testid="stChatMessage"] {
        padding: 15px;
        border-radius: 10px;
        margin-bottom: 15px;
    }
    [data-testid="stChatMessage"].user {
        background-color: #f0f2f6;
    }
</style>
""", unsafe_allow_html=True)
st.markdown("""
Analyze demographic, housing, and financial patterns across consumer groups.  
Ask natural language questions about the ACORN dataset or request visualizations/predictions.
""")

# Initialize session state
if 'df' not in st.session_state:
    st.session_state.df = None
if 'table_name' not in st.session_state:
    st.session_state.table_name = "acorn_data"
if 'row_count' not in st.session_state:
    st.session_state.row_count = None
if 'column_names' not in st.session_state:
    st.session_state.column_names = []
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []
if 'current_prediction' not in st.session_state:
    st.session_state.current_prediction = None
if 'current_visualization' not in st.session_state:
    st.session_state.current_visualization = None

# Configuration sidebar
with st.sidebar:
    st.header("⚙️ Configuration")
    GOOGLE_API_KEY = st.text_input("Enter Gemini API Key", type="password", 
                                  help="Get your API key from https://aistudio.google.com/app/apikey")
    
    # Database connection section
    st.subheader("🔌 Database Connection")
    db_user = st.text_input("DB Username", "postgres")
    db_pass = st.text_input("DB Password", type="password")
    db_host = st.text_input("DB Host", "localhost")
    db_port = st.text_input("DB Port", "5432")
    db_name = st.text_input("DB Name", "acorn_db")
    
    # Table selection
    st.subheader("📊 Data Settings")
    st.session_state.table_name = st.text_input("Table Name", "acorn_data")
    
    # Model selection
    st.subheader("🤖 AI Model Selection")
    gemini_model = st.selectbox(
        "Gemini Model",
        ("gemini-1.0-pro", "gemini-1.5-flash", "gemini-1.5-pro"),
        index=0,
        help="Choose the Gemini model version. gemini-1.5 models require API access"
    )
    
    # Visualization theme
    st.subheader("🎨 Visualization Theme")
    chart_theme = st.selectbox(
        "Color Theme",
        ("Plotly", "Seaborn", "GGPlot", "Solar", "Deep", "Dark", "Set1", "Pastel"),
        index=0
    )
    
    # Advanced settings
    st.subheader("⚙️ Advanced Settings")
    prediction_samples = st.slider("Prediction Sample Size", 100, 10000, 5000, 100,
                                  help="Number of samples to use for prediction models")
    max_columns = st.slider("Max Columns to Display", 5, 50, 15, 1,
                           help="Maximum columns to show in data previews")

# Create database connection
if db_user and db_pass and db_host and db_port and db_name:
    DATABASE_URL = f"postgresql://{db_user}:{db_pass}@{db_host}:{db_port}/{db_name}"
    try:
        engine = create_engine(DATABASE_URL)
        conn = engine.connect()
        
        # Check if table exists
        inspector = inspect(engine)
        if st.session_state.table_name not in inspector.get_table_names():
            st.sidebar.error(f"Table '{st.session_state.table_name}' does not exist in database!")
            st.session_state.row_count = None
        else:
            st.sidebar.success(f"Connected to table: {st.session_state.table_name}")
            
            # Get exact row count and column names
            try:
                # Get row count
                count_query = text(f"SELECT COUNT(*) AS exact_row_count FROM {st.session_state.table_name}")
                result = conn.execute(count_query).fetchone()
                st.session_state.row_count = result[0]
                
                # Get column names
                col_query = text(f"""
                    SELECT column_name 
                    FROM information_schema.columns 
                    WHERE table_name = '{st.session_state.table_name}'
                """)
                col_result = conn.execute(col_query).fetchall()
                st.session_state.column_names = [col[0] for col in col_result]
                
                st.sidebar.info(f"Exact row count: {st.session_state.row_count}")
                st.sidebar.info(f"Columns: {', '.join(st.session_state.column_names[:5])}{'...' if len(st.session_state.column_names) > 5 else ''}")
            except exc.SQLAlchemyError as e:
                st.sidebar.error(f"Failed to get metadata: {str(e)}")
                st.session_state.row_count = None
                st.session_state.column_names = []
    except exc.SQLAlchemyError as e:
        st.sidebar.error(f"Database connection failed: {str(e)}")
        engine = None
        conn = None
        st.session_state.row_count = None
        st.session_state.column_names = []
else:
    engine = None
    conn = None
    st.session_state.row_count = None
    st.session_state.column_names = []

# Initialize Gemini
if GOOGLE_API_KEY:
    try:
        genai.configure(api_key=GOOGLE_API_KEY)
        # Create model instance
        model = genai.GenerativeModel(gemini_model)
        st.sidebar.success("Gemini API connected!")
    except Exception as e:
        st.sidebar.error(f"Gemini connection failed: {str(e)}")
        model = None
else:
    model = None

# Sample queries
with st.expander("💡 Example Queries", expanded=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("**📈 Data Questions:**")
        st.markdown("""
        - Show age distribution
        - List housing types in Wales
        - Compare income levels
        - How many rows are there?
        - What is the average of acorn_m?
        """)
    with col2:
        st.markdown("**📊 Visualizations:**")
        st.markdown("""
        - Visualize income distribution
        - Plot housing values over time
        - Show finance correlations
        - Create a heatmap of acorn groups
        """)
    with col3:
        st.markdown("**🔮 Predictions:**")
        st.markdown("""
        - Predict acorn_k values
        - Forecast finance trends
        - Estimate housing values
        - What will be acorn_q next quarter?
        """)

# Function definitions
def execute_query(query):
    """Execute SQL query with transaction recovery"""
    try:
        # Reset connection if in failed state
        if conn and conn.closed:
            conn.connection.rollback()
            conn.connection = engine.raw_connection()
            
        result = pd.read_sql(text(query), conn)
        return result
    except exc.SQLAlchemyError as e:
        # Rollback transaction on error
        try:
            if conn:
                conn.rollback()
        except:
            pass
        return pd.DataFrame({"error": [str(e)]})

def clean_sql_response(response_text):
    """Clean and extract SQL from Gemini response"""
    # Remove markdown code blocks
    clean_text = re.sub(r'```sql|```', '', response_text)
    
    # Extract the first SQL statement
    sql_match = re.search(r'SELECT.*?;', clean_text, re.DOTALL | re.IGNORECASE)
    if sql_match:
        return sql_match.group(0).strip()
    
    # Fallback to simple query
    return f"SELECT * FROM {st.session_state.table_name} LIMIT 10;"

def correct_column_names(sql_query):
    """Fix common column name typos using actual column list"""
    if not st.session_state.column_names:
        return sql_query
        
    # Find and replace column names
    for col in st.session_state.column_names:
        # Case-insensitive match with word boundaries
        pattern = re.compile(rf'\b{re.escape(col)}\b', re.IGNORECASE)
        sql_query = pattern.sub(col, sql_query)
        
    return sql_query

def generate_sql(natural_language_query):
    """Generate SQL with robust error handling"""
    if not model:
        return f"SELECT * FROM {st.session_state.table_name} LIMIT 10;"
    
    # Explicitly handle row count queries
    if any(phrase in natural_language_query.lower() for phrase in 
           ["how many rows", "number of rows", "total rows", "row count"]):
        return f"SELECT COUNT(*) AS exact_row_count FROM {st.session_state.table_name}"
    
    # Add actual column names to prompt
    col_list = "\n- ".join(st.session_state.column_names)
    schema_info = f"""
    Table: {st.session_state.table_name}
    Columns: 
    - {col_list}
    """
    
    prompt = f"""
    Convert this natural language query to valid PostgreSQL SQL. Use table '{st.session_state.table_name}'.
    Important: 
    - Use ONLY column names from this exact list: {', '.join(st.session_state.column_names)}
    - Column names are CASE-SENSITIVE
    - For ACORN columns, use exact names like acorn_a, acorn_b, etc.
    - Return ONLY SQL code, no explanations
    - For aggregations, use SUM/AVG with appropriate grouping
    - Handle special characters in reference column
    - Use ILIKE for text matching
    - Include LIMIT 100 if no limit specified
    
    Query: {natural_language_query}
    """
    
    try:
        # Add retry logic for rate limits
        for attempt in range(3):
            try:
                response = model.generate_content(prompt)
                sql = clean_sql_response(response.text)
                
                # Correct column names
                corrected_sql = correct_column_names(sql)
                if sql != corrected_sql:
                    st.info(f"Corrected SQL column names")
                return corrected_sql
            except Exception as e:
                if "quota" in str(e).lower() or "429" in str(e):
                    wait_time = 10 * (attempt + 1)
                    st.warning(f"API quota exceeded. Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                    continue
                else:
                    raise
        return f"SELECT * FROM {st.session_state.table_name} LIMIT 10;"
    except Exception as e:
        st.error(f"SQL generation error: {str(e)}")
        return f"SELECT * FROM {st.session_state.table_name} LIMIT 10;"

def generate_visualization(df, query):
    """Generate modern interactive visualizations with Plotly"""
    if df.empty or 'error' in df.columns:
        return None
    
    # Clean column names for visualization
    df.columns = [col.replace("_", " ").title() for col in df.columns]
    
    # Determine visualization type
    try:
        if len(df) == 1:
            # Pie chart for single row
            values = df.iloc[0, 3:].values
            labels = df.columns[3:]
            fig = px.pie(values=values, names=labels, 
                         title=f"Distribution: {query[:50]}...",
                         hole=0.3, color_discrete_sequence=px.colors.sequential.Plasma)
            fig.update_traces(textposition='inside', textinfo='percent+label')
            fig.update_layout(showlegend=False)
            
        elif "acorn" in query.lower():
            # Stacked bar chart for acorn groups
            fig = px.bar(df, x=df.columns[0], y=df.columns[3:], 
                         title=f"ACORN Distribution: {query[:50]}...",
                         color_discrete_sequence=getattr(px.colors.qualitative, chart_theme))
            fig.update_layout(barmode='stack', xaxis_title=df.columns[0], yaxis_title="Value")
            
        elif "trend" in query.lower() or "over time" in query.lower():
            # Line chart for trends
            fig = px.line(df, x=df.columns[0], y=df.columns[1:], 
                          title=f"Trend Analysis: {query[:50]}...",
                          markers=True, color_discrete_sequence=getattr(px.colors.sequential, chart_theme))
            fig.update_layout(xaxis_title=df.columns[0], yaxis_title="Value")
            
        elif "comparison" in query.lower() and len(df.columns) > 5:
            # Correlation heatmap
            corr = df.corr().round(2)
            fig = px.imshow(corr, text_auto=True, aspect="auto",
                           title=f"Correlation Matrix: {query[:50]}...",
                           color_continuous_scale=px.colors.diverging.RdBu_r)
            fig.update_layout(xaxis_showgrid=False, yaxis_showgrid=False)
            
        elif "distribution" in query.lower():
            # Box plot for distributions
            fig = px.box(df.melt(value_vars=df.columns[3:]), 
                         x="variable", y="value", 
                         title=f"Distribution: {query[:50]}...",
                         color="variable", 
                         color_discrete_sequence=getattr(px.colors.qualitative, chart_theme))
            fig.update_layout(showlegend=False, xaxis_title="", yaxis_title="Value")
            
        else:  # Default visualization
            # Interactive bar chart
            if len(df) > 15:
                df = df.head(10)
            fig = px.bar(df, x=df.columns[0], y=df.columns[1:], 
                         title=f"Data Overview: {query[:50]}...",
                         barmode='group', 
                         color_discrete_sequence=getattr(px.colors.sequential, chart_theme))
            fig.update_layout(xaxis_title=df.columns[0], yaxis_title="Value")
            
        return fig
        
    except Exception as e:
        st.error(f"Visualization error: {str(e)}")
        return None

def generate_prediction(df, target_col):
    """Generate predictions with modern models and visualizations"""
    if df.empty or len(df) < 20:
        return "Insufficient data for prediction", None, None
    
    # Prepare data - include both numeric and categorical columns
    try:
        # Convert categorical columns to numeric
        df_processed = df.copy()
        for col in df_processed.columns:
            if df_processed[col].dtype == 'object':
                df_processed[col] = pd.factorize(df_processed[col])[0]
                
        # Handle missing values
        df_processed = df_processed.dropna()
        
        if target_col not in df_processed.columns:
            return "Target column not found in data", None, None
        
        # Limit data size for performance
        if len(df_processed) > prediction_samples:
            df_processed = df_processed.sample(prediction_samples, random_state=42)
        
        X = df_processed.drop(columns=[target_col], errors='ignore')
        y = df_processed[target_col]
        
        if len(X.columns) == 0:
            return "No features available for prediction", None, None
            
        if len(X) < 10:
            return "Insufficient data samples for prediction", None, None
    except Exception as e:
        return f"Data preparation failed: {str(e)}", None, None
    
    try:
        # Split and scale data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train models
        rf_model = RandomForestRegressor(n_estimators=100, random_state=42)
        gb_model = GradientBoostingRegressor(n_estimators=100, random_state=42)
        
        rf_model.fit(X_train_scaled, y_train)
        gb_model.fit(X_train_scaled, y_train)
        
        # Evaluate models
        rf_accuracy = rf_model.score(X_test_scaled, y_test)
        gb_accuracy = gb_model.score(X_test_scaled, y_test)
        
        # Feature importance plot
        fig = sp.make_subplots(rows=1, cols=2, subplot_titles=(
            f"Random Forest Feature Importance for {target_col}",
            f"Gradient Boosting Feature Importance for {target_col}"
        ))
        
        # Random Forest importance
        rf_importances = rf_model.feature_importances_
        rf_features = X.columns
        rf_df = pd.DataFrame({'Feature': rf_features, 'Importance': rf_importances})
        rf_df = rf_df.sort_values('Importance', ascending=False).head(10)
        
        fig.add_trace(
            go.Bar(
                x=rf_df['Importance'], 
                y=rf_df['Feature'], 
                orientation='h',
                marker_color=px.colors.sequential.Plasma,
                name='Random Forest'
            ),
            row=1, col=1
        )
        
        # Gradient Boosting importance
        gb_importances = gb_model.feature_importances_
        gb_df = pd.DataFrame({'Feature': rf_features, 'Importance': gb_importances})
        gb_df = gb_df.sort_values('Importance', ascending=False).head(10)
        
        fig.add_trace(
            go.Bar(
                x=gb_df['Importance'], 
                y=gb_df['Feature'], 
                orientation='h',
                marker_color=px.colors.sequential.Viridis,
                name='Gradient Boosting'
            ),
            row=1, col=2
        )
        
        fig.update_layout(
            height=600,
            showlegend=False,
            title_text=f"Feature Importance for Predicting {target_col}",
            title_x=0.5
        )
        
        # Actual vs Predicted plot
        y_pred_rf = rf_model.predict(X_test_scaled)
        y_pred_gb = gb_model.predict(X_test_scaled)
        
        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=y_test, y=y_pred_rf,
            mode='markers',
            name='Random Forest',
            marker=dict(color='blue', size=8, opacity=0.6)
        ))
        fig2.add_trace(go.Scatter(
            x=y_test, y=y_pred_gb,
            mode='markers',
            name='Gradient Boosting',
            marker=dict(color='red', size=8, opacity=0.6)
        ))
        fig2.add_trace(go.Scatter(
            x=[min(y_test), max(y_test)], 
            y=[min(y_test), max(y_test)],
            mode='lines',
            name='Perfect Prediction',
            line=dict(color='black', dash='dash')
        ))
        
        fig2.update_layout(
            title='Actual vs Predicted Values',
            xaxis_title='Actual Values',
            yaxis_title='Predicted Values',
            height=500
        )
        
        # Combine results
        result = f"""
        **Prediction Results for {target_col}**
        - Random Forest R²: {rf_accuracy:.2%}
        - Gradient Boosting R²: {gb_accuracy:.2%}
        - Top Features: {', '.join(rf_df['Feature'].head(3).tolist())}
        """
        
        return result, fig, fig2
    except Exception as e:
        return f"Prediction modeling failed: {str(e)}", None, None

def extract_target_column(query):
    """Extract target column name from natural language query"""
    if not model:
        return None
        
    prompt = f"""
    Extract the target column name for prediction from this user query. 
    Return ONLY the column name if found, otherwise return "None".
    
    Query: "{query}"
    """
    
    try:
        response = model.generate_content(prompt)
        target = response.text.strip()
        if target in st.session_state.column_names:
            return target
        return None
    except:
        return None

def find_numeric_target(df):
    """Find a suitable numeric target column in the DataFrame"""
    # Look for columns that might be targets
    possible_targets = ['income', 'price', 'value', 'salary', 'revenue', 'cost', 
                        'amount', 'rate', 'score', 'index', 'acorn_', 'finance_']
    
    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    
    # First look for exact matches
    for col in numeric_cols:
        if any(keyword in col.lower() for keyword in possible_targets):
            return col
    
    # Then look for any numeric column
    if numeric_cols:
        return numeric_cols[0]
    
    # If no numeric columns, try to convert string columns
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                # Attempt to convert to numeric
                converted = pd.to_numeric(df[col], errors='coerce')
                if not converted.isnull().all():
                    return col
            except:
                continue
                
    return None

# Chat history display
st.subheader("💬 Chat with ACORN Assistant")
for msg in st.session_state.chat_history:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        
        # Display visualization if exists
        if msg["role"] == "assistant" and "visualization" in msg:
            st.plotly_chart(msg["visualization"], use_container_width=True)
            
        # Display prediction if exists
        if msg["role"] == "assistant" and "prediction" in msg:
            st.markdown(msg["prediction"]["result"])
            st.plotly_chart(msg["prediction"]["fig1"], use_container_width=True)
            st.plotly_chart(msg["prediction"]["fig2"], use_container_width=True)

# Main chat interface
user_query = st.chat_input("Ask about ACORN data (e.g., 'Show age distribution', 'Visualize housing values')...")

if user_query:
    # Add user message to chat history
    st.session_state.chat_history.append({"role": "user", "content": user_query})
    
    # Display user message
    with st.chat_message("user"):
        st.markdown(user_query)
    
    # Process query
    with st.chat_message("assistant", avatar="📊"):
        if not engine:
            st.error("Database not connected. Check configuration in sidebar.")
        elif not model:
            st.error("Gemini API not connected. Check API key in sidebar.")
        else:
            with st.spinner("🔍 Analyzing data..."):
                # Handle row count queries directly
                if any(phrase in user_query.lower() for phrase in 
                       ["how many rows", "number of rows", "total rows", "row count"]):
                    if st.session_state.row_count is not None:
                        response = f"**✅ Total Rows:** {st.session_state.row_count}"
                        st.markdown(response)
                        st.session_state.chat_history.append({"role": "assistant", "content": response})
                    else:
                        response = "Row count not available. Check database connection."
                        st.error(response)
                        st.session_state.chat_history.append({"role": "assistant", "content": response})
                
                # Handle prediction requests
                elif "predict" in user_query.lower():
                    try:
                        # Generate and execute SQL
                        sql_query = generate_sql(user_query)
                        df = execute_query(sql_query)
                        
                        # Show SQL query
                        with st.expander("🔍 Generated SQL"):
                            st.code(sql_query)
                        
                        if 'error' in df.columns:
                            response = f"Database error: {df['error'][0]}"
                            st.error(response)
                            st.session_state.chat_history.append({"role": "assistant", "content": response})
                        
                        elif df.empty:
                            response = "No data found for your query"
                            st.warning(response)
                            st.session_state.chat_history.append({"role": "assistant", "content": response})
                        
                        else:
                            # Determine target column
                            target_col = extract_target_column(user_query)
                            
                            if not target_col:
                                # Use automatic target detection
                                target_col = find_numeric_target(df)
                                if target_col:
                                    st.info(f"Using detected prediction target: {target_col}")
                                else:
                                    st.error("No suitable target column found for prediction")
                                    st.session_state.chat_history.append({
                                        "role": "assistant", 
                                        "content": "Prediction failed: No suitable target column found"
                                    })
                                    target_col = None
                            
                            # Only proceed if we have a target_col
                            if target_col:
                                result, fig1, fig2 = generate_prediction(df, target_col)
                                
                                if fig1 and fig2:
                                    st.markdown(result)
                                    st.plotly_chart(fig1, use_container_width=True)
                                    st.plotly_chart(fig2, use_container_width=True)
                                    
                                    # Store prediction in chat history
                                    st.session_state.chat_history.append({
                                        "role": "assistant", 
                                        "content": f"Prediction for: '{user_query}'",
                                        "prediction": {
                                            "result": result,
                                            "fig1": fig1,
                                            "fig2": fig2
                                        }
                                    })
                                else:
                                    st.error(result)
                                    st.session_state.chat_history.append({
                                        "role": "assistant", 
                                        "content": f"Prediction failed: {result}"
                                    })
                    
                    except Exception as e:
                        error_msg = f"Error processing prediction: {str(e)}"
                        st.error(error_msg)
                        st.session_state.chat_history.append({
                            "role": "assistant", 
                            "content": error_msg
                        })
                
                # Handle visualization requests
                elif any(word in user_query.lower() for word in ["visualize", "plot", "graph", "chart", "show me"]):
                    try:
                        # Generate and execute SQL
                        sql_query = generate_sql(user_query)
                        df = execute_query(sql_query)
                        
                        # Show SQL query
                        with st.expander("🔍 Generated SQL"):
                            st.code(sql_query)
                        
                        if 'error' in df.columns:
                            response = f"Database error: {df['error'][0]}"
                            st.error(response)
                            st.session_state.chat_history.append({"role": "assistant", "content": response})
                        
                        elif df.empty:
                            response = "No data found for your query"
                            st.warning(response)
                            st.session_state.chat_history.append({"role": "assistant", "content": response})
                        
                        else:
                            fig = generate_visualization(df, user_query)
                            if fig:
                                st.plotly_chart(fig, use_container_width=True)
                                st.success("✅ Interactive visualization created!")
                                
                                # Store visualization in chat history
                                response = f"Visualization for: '{user_query}'"
                                st.session_state.chat_history.append({
                                    "role": "assistant", 
                                    "content": response,
                                    "visualization": fig
                                })
                            else:
                                response = "Could not generate visualization"
                                st.warning(response)
                                st.session_state.chat_history.append({"role": "assistant", "content": response})
                    
                    except Exception as e:
                        error_msg = f"Error processing visualization: {str(e)}"
                        st.error(error_msg)
                        st.session_state.chat_history.append({
                            "role": "assistant", 
                            "content": error_msg
                        })
                
                # Handle greetings
                elif any(word in user_query.lower() for word in ["hello", "hi", "hey"]):
                    response = "👋 Hello! I'm your ACORN data assistant. Ask me about demographics, housing, finance, or request visualizations/predictions."
                    st.markdown(response)
                    st.session_state.chat_history.append({"role": "assistant", "content": response})
                
                # Handle all other data requests
                else:
                    try:
                        # Generate and execute SQL
                        sql_query = generate_sql(user_query)
                        df = execute_query(sql_query)
                        
                        # Show SQL query
                        with st.expander("🔍 Generated SQL"):
                            st.code(sql_query)
                        
                        if 'error' in df.columns:
                            response = f"Database error: {df['error'][0]}"
                            st.error(response)
                            st.session_state.chat_history.append({"role": "assistant", "content": response})
                        
                        elif df.empty:
                            response = "No data found for your query"
                            st.warning(response)
                            st.session_state.chat_history.append({"role": "assistant", "content": response})
                        
                        else:
                            # Show data preview
                            st.markdown(f"**📋 Data Preview ({len(df)} rows):**")
                            st.dataframe(df.head(10), use_container_width=True)
                            
                            # Generate AI summary
                            with st.spinner("💡 Generating insights..."):
                                prompt = f"""
                                Based on this dataset snippet: 
                                {df.head(3).to_markdown()}
                                
                                Answer the user's query concisely: "{user_query}"
                                Highlight key numbers, trends, and comparisons.
                                Keep response professional and under 5 sentences.
                                """
                                try:
                                    response = model.generate_content(prompt)
                                    insights = response.text
                                    st.markdown("**🔑 Key Insights:**")
                                    st.markdown(insights)
                                    
                                    # Add to chat history
                                    st.session_state.chat_history.append({
                                        "role": "assistant", 
                                        "content": f"**Data Preview**\n{insights}"
                                    })
                                except Exception as e:
                                    error_msg = f"Insight generation failed: {str(e)}"
                                    st.error(error_msg)
                                    st.session_state.chat_history.append({
                                        "role": "assistant", 
                                        "content": error_msg
                                    })
                    
                    except Exception as e:
                        error_msg = f"Error processing request: {str(e)}"
                        st.error(error_msg)
                        st.session_state.chat_history.append({
                            "role": "assistant", 
                            "content": error_msg
                        })

# Add sample data preview
with st.expander("📁 Dataset Preview", expanded=False):
    if engine and st.session_state.table_name and st.session_state.row_count is not None:
        st.caption(f"📊 Total rows in dataset: {st.session_state.row_count}")
        st.caption(f"🗂️ Columns: {', '.join(st.session_state.column_names[:8])}{'...' if len(st.session_state.column_names) > 8 else ''}")
        
        sample_query = f"SELECT * FROM {st.session_state.table_name} LIMIT 10"
        try:
            sample_df = execute_query(sample_query)
            if not sample_df.empty:
                st.dataframe(sample_df, use_container_width=True)
                st.caption(f"👀 Showing 10 of {st.session_state.row_count} rows | {sample_df.shape[1]} columns")
                
                # Quick stats
                st.subheader("⚡ Quick Statistics")
                num_cols = sample_df.select_dtypes(include=np.number).columns.tolist()
                if num_cols:
                    stats_df = sample_df[num_cols].describe().T.round(2)
                    st.dataframe(stats_df)
            else:
                st.warning("Could not load sample data")
        except Exception as e:
            st.warning(f"Could not load sample data: {str(e)}")
    elif st.session_state.row_count is None:
        st.warning("Row count not available. Check database connection.")
    else:
        st.warning("Connect to database to see preview")

# Add footer
st.divider()
