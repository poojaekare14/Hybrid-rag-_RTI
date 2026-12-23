import streamlit as st
from rag import get_hybrid_rag_chain
from pathlib import Path
import zipfile

google_api_key = st.secrets.get("GOOGLE_API_KEY")

if not google_api_key:
    st.error("Google API key is missing. Please configure secrets.toml.")
    st.stop()

BASE_DIR = Path(__file__).resolve().parent

DB_PATH = BASE_DIR / "RTI_qdrant_hybrid"
ZIP_PATH = BASE_DIR / "RTI_qdrant_hybrid.zip"

if not DB_PATH.exists():
    with zipfile.ZipFile(ZIP_PATH, "r") as zip_ref:
        zip_ref.extractall(BASE_DIR)


st.set_page_config(
    page_title="RTI Citizen Assistant",
    page_icon="📘",
    layout="centered",
)

# Custom dark theme
st.markdown(
    """
    <style>
    .stApp {
        background-color: #000000;
        color: #FFFFFF;
    }

    [data-testid="stHeader"] {
        background-color: #000000;
    }

    [data-testid="stSidebar"] {
        background-color: #101010;
    }

    h1, h2, h3, p, label, .stMarkdown {
        color: #FFFFFF !important;
    }

    /* Text input */
    div[data-testid="stTextInput"] input {
        background-color: #171717 !important;
        color: #FFFFFF !important;
        border: 1px solid #555555 !important;
    }

    div[data-testid="stTextInput"] input::placeholder {
        color: #AAAAAA !important;
    }

    /* Get Answer button */
    div.stButton > button {
        background-color: #2563EB !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px;
        font-weight: 600;
    }

    div.stButton > button p {
        color: #FFFFFF !important;
    }

    div.stButton > button:hover {
        background-color: #1D4ED8 !important;
    }

    /* Alerts */
    div[data-testid="stAlert"] {
        background-color: #171717;
        color: #FFFFFF;
    }

    </style>
    """,
    unsafe_allow_html=True,
)

# Application title
st.title("📘 RTI Citizen Assistance")

st.caption(
    "Ask questions about the RTI Act, 2005 and RTI Rules, 2012."
)

st.markdown(
    "Enter your question below. Answers are generated using the "
    "provided RTI documents."
)

# User question
question = st.text_input(
    "Your question",
    placeholder="Example: What is the RTI application fee?",
)

# Generate answer
if st.button("Get Answer"):
    if not question.strip():
        st.warning("Please enter a question.")
    else:
        try:
            with st.spinner(
                "Searching the RTI documents and generating an answer..."
            ):
                rag_chain = get_hybrid_rag_chain()
                answer = rag_chain.invoke(question)

            st.subheader("Answer")
            st.write(answer)

        except Exception as error:
            st.error(f"Something went wrong: {error}")
