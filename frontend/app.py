"""
Streamlit web interface for Medical LLM
"""
import streamlit as st
import sys
import os
import json
from pathlib import Path

# Add the parent directory to the path to import the inference module
sys.path.append(str(Path(__file__).parent.parent))

from evaluation.inference import MedicalLLMInference

# Page configuration
st.set_page_config(
    page_title="Medical LLM",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS for clean, minimal design
st.markdown("""
<style>
    .main-header {
        text-align: center;
        margin-bottom: 2rem;
    }
    .main-title {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0.5rem;
    }
    .main-subtitle {
        font-size: 1.2rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .chat-container {
        background-color: #f8f9fa;
        border-radius: 10px;
        padding: 1.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-radius: 15px;
        padding: 1rem;
        margin-bottom: 1rem;
        border-left: 4px solid #2196f3;
    }
    .bot-message {
        background-color: white;
        border-radius: 15px;
        padding: 1.5rem;
        margin-bottom: 1rem;
        border: 1px solid #e0e0e0;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    .section-title {
        font-size: 1.3rem;
        font-weight: bold;
        color: #1f77b4;
        margin-bottom: 0.5rem;
        border-bottom: 2px solid #e0e0e0;
        padding-bottom: 0.5rem;
    }
    .section-content {
        margin-bottom: 1.5rem;
        line-height: 1.6;
    }
    .counterfactual-item {
        background-color: #f5f5f5;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
        border-left: 3px solid #ff9800;
    }
    .cf-label {
        font-weight: bold;
        color: #ff9800;
        margin-bottom: 0.5rem;
    }
    .cf-content {
        margin-left: 1rem;
    }
    .loading {
        text-align: center;
        padding: 2rem;
        color: #666;
    }
    .error {
        background-color: #ffebee;
        border-radius: 8px;
        padding: 1rem;
        color: #c62828;
        border-left: 4px solid #f44336;
    }
</style>
""", unsafe_allow_html=True)

def initialize_model():
    """Initialize the Medical LLM model"""
    try:
        model_path = "./models/medical_llm_finetuned"
        adapter_path = model_path if os.path.exists(model_path) else None
        if adapter_path is None:
            st.warning("⚠️ Finetuned adapter not found; running in base-model mode (slower/less specialized).")
        
        with st.spinner("Loading Medical LLM model..."):
            inference = MedicalLLMInference(adapter_path)
        return inference
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None

def _is_numeric_query(question: str) -> bool:
    """Detect if the query contains numeric/lab values"""
    import re
    combined_text = question.lower()
    
    # Check for common numeric patterns
    numeric_patterns = [
        r'\b\d+/\d+\b',  # BP readings like 140/90
        r'\b\d+\.\d+\b',  # Decimal values like 7.2
        r'\b\d+\s*(mg/dl|mmol/l|mg/l|mcg/dl|ng/ml|pg/ml)\b',  # Lab units
        r'\bbp\s*\d+',  # Blood pressure
        r'\bhba1c\s*\d+',  # HbA1c
        r'\bcreatinine\s*\d+',  # Creatinine
        r'\bpotassium\s*\d+',  # Potassium
        r'\bbmi\s*\d+',  # BMI
        r'\begfr\s*\d+',  # eGFR
        r'\bglucose\s*\d+',  # Glucose
        r'\bheart\s*rate\s*\d+',  # Heart rate
        r'\btemperature\s*\d+',  # Temperature
    ]
    
    for pattern in numeric_patterns:
        if re.search(pattern, combined_text):
            return True
    
    return False

def display_counterfactuals(counterfactuals):
    """Display counterfactuals in an organized format"""
    for i, cf in enumerate(counterfactuals, 1):
        with st.container():
            st.markdown(f"""
            <div class="counterfactual-item">
                <div class="cf-label">Counterfactual {i}</div>
                <div class="cf-content">
                    <strong>If:</strong> {cf.get('if', 'N/A')}<br>
                    <strong>Then:</strong> {cf.get('then_change', 'N/A')}<br>
                    <strong>Because:</strong> {cf.get('because', 'N/A')}<br>
                    <strong>Next Steps:</strong> {cf.get('next_steps', 'N/A')}
                </div>
            </div>
            """, unsafe_allow_html=True)

def main():
    # Header
    st.markdown("""
    <div class="main-header">
        <div class="main-title">🏥 Medical LLM</div>
        <div class="main-subtitle">Enhanced AI Assistant with Disease-Specific Knowledge & Numeric Reasoning</div>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state FIRST
    if 'messages' not in st.session_state:
        st.session_state.messages = []
    
    if 'model' not in st.session_state:
        st.session_state.model = initialize_model()
    
    # Enhanced capabilities info (AFTER initialization)
    if not st.session_state.messages:
        st.info("""
        **🎯 Enhanced Capabilities:**
        
        **📝 Text Queries:** Ask about diseases, symptoms, treatments, and clinical guidelines
        **🔢 Numeric Queries:** Input lab values, vitals, and measurements for clinical interpretation
        **📊 Structured Output:** Always get Answer + Explanation + 3 Counterfactuals
        
        """)
    
    # Sidebar for model status and capabilities
    with st.sidebar:
        st.header("Model Status")
        if st.session_state.model:
            st.success("✅ Model Loaded")
            st.info("Ready to answer medical questions")
            
            st.markdown("---")
            st.header("🚀 Enhanced Capabilities")
            
            st.markdown("**📝 Text Queries:**")
            st.success("• Disease symptoms & treatment")
            st.success("• Clinical guidelines")
            st.success("• Evidence-based medicine")
            
            st.markdown("**🔢 Numeric Queries:**")
            st.success("• Blood pressure readings")
            st.success("• Lab values (HbA1c, eGFR)")
            st.success("• Clinical interpretation")
            st.success("• Treatment adjustments")
            
            st.markdown("**📊 Output Format:**")
            st.success("• Answer + Explanation")
            st.success("• 3 Counterfactuals")
            st.success("• Professional medical language")
            
        else:
            st.error("❌ Model Not Available")
            st.info("Please ensure the model is trained and available")
    
    # Main chat interface
    st.markdown("### 💬 Ask a Medical Question")
    
    # Chat input
    prompt = st.chat_input("Enter your medical question here...")
    
    # Chat input processing
    if prompt:
        # Add user message to chat history
        st.session_state.messages.append({"role": "user", "content": prompt})
        
        # Display user message with numeric query detection
        with st.chat_message("user"):
            # Check if this is a numeric query
            try:
                is_numeric = _is_numeric_query(prompt)
                query_type = "🔢 **Numeric/Lab Query**" if is_numeric else "📝 **Text Query**"
            except:
                query_type = "📝 **Text Query**"
            
            st.markdown(f"""
            <div class="user-message">
                <strong>You:</strong> {prompt}
                <br><small>{query_type}</small>
            </div>
            """, unsafe_allow_html=True)
        
        # Generate response if model is available
        if st.session_state.model:
            with st.chat_message("assistant"):
                with st.spinner("🤔 Thinking..."):
                    try:
                        # Generate structured response
                        response = st.session_state.model.generate_structured_response(prompt)
                        
                        # Add bot response to chat history
                        st.session_state.messages.append({"role": "assistant", "content": response})
                        
                        # Display the structured response in plain text format
                        st.markdown("**📋 Answer:**")
                        st.write(response.get('Answer', 'No answer generated'))
                        
                        st.markdown("**💡 Explanation:**")
                        st.write(response.get('Explanation', 'No explanation generated'))
                        
                        st.markdown("**🔄 Counterfactuals:**")
                        for i, cf in enumerate(response.get('Counterfactuals', []), 1):
                            st.markdown(f"**{i}.** If {cf.get('if', 'N/A')}")
                            st.markdown(f"    Then: {cf.get('then_change', 'N/A')}")
                            st.markdown(f"    Because: {cf.get('because', 'N/A')}")
                            st.markdown(f"    Next Steps: {cf.get('next_steps', 'N/A')}")
                            st.write("")
                        
                    except Exception as e:
                        error_msg = f"Error generating response: {str(e)}"
                        st.error(error_msg)
                        st.session_state.messages.append({"role": "assistant", "content": error_msg})
        else:
            st.error("Model not available. Please check the model status in the sidebar.")
    
    # Display chat history
    if 'messages' in st.session_state and st.session_state.messages:
        st.markdown("---")
        st.markdown("### 📚 Chat History")
        
        for message in st.session_state.messages:
            if message["role"] == "user":
                with st.chat_message("user"):
                    st.markdown(f"""
                    <div class="user-message">
                        <strong>You:</strong> {message["content"]}
                    </div>
                    """, unsafe_allow_html=True)
            else:
                with st.chat_message("assistant"):
                    # Check if it's an error message (string) or structured response (dict)
                    if isinstance(message["content"], str) and message["content"].startswith("Error:"):
                        st.error(message["content"])
                    elif isinstance(message["content"], dict):
                        # Display structured response from history in plain text format
                        response = message["content"]
                        st.markdown("**📋 Answer:**")
                        st.write(response.get('Answer', 'No answer generated'))
                        
                        st.markdown("**💡 Explanation:**")
                        st.write(response.get('Explanation', 'No explanation generated'))
                        
                        st.markdown("**🔄 Counterfactuals:**")
                        for i, cf in enumerate(response.get('Counterfactuals', []), 1):
                            st.markdown(f"**{i}.** If {cf.get('if', 'N/A')}")
                            st.markdown(f"    Then: {cf.get('then_change', 'N/A')}")
                            st.markdown(f"    Because: {cf.get('because', 'N/A')}")
                            st.markdown(f"    Next Steps: {cf.get('next_steps', 'N/A')}")
                            st.write("")
                    else:
                        # Fallback for unexpected content types
                        st.warning(f"Unexpected response format: {type(message['content'])}")
                        st.write(message["content"])
    
    # Clear chat button
    if 'messages' in st.session_state and st.session_state.messages:
        if st.button("🗑️ Clear Chat History"):
            st.session_state.messages = []
            st.rerun()

if __name__ == "__main__":
    main()