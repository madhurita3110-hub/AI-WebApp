import streamlit as st
from langchain_ollama import OllamaLLM
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import InMemoryChatMessageHistory
from duckduckgo_search import DDGS

# ------------------------
# Page Config
# ------------------------
st.set_page_config(page_title="AI Assistant Pro", page_icon="🤖", layout="wide")

# ------------------------
# Sidebar Controls
# ------------------------
st.sidebar.title("⚙️ Settings")

model_name = st.sidebar.selectbox(
    "Choose Model",
    ["mistral", "llama3"]
)

temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)

system_prompt = st.sidebar.text_area(
    "System Prompt",
    "You are a helpful, smart, human-like AI assistant."
)

if st.sidebar.button("🗑 Clear Chat"):
    st.session_state.messages = []

# ------------------------
# Title
# ------------------------
st.title("🤖 AI Assistant Pro")
st.caption("Powered by LangChain + Ollama + Web Search")

# ------------------------
# Initialize LLM
# ------------------------
llm = OllamaLLM(model=model_name, temperature=temperature)

prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    MessagesPlaceholder(variable_name="history"),
    ("human", "{input}")
])

chain = prompt | llm

# ------------------------
# Memory Store
# ------------------------
store = {}

def get_session_history(session_id: str):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

conversation = RunnableWithMessageHistory(
    runnable=chain,
    get_session_history=get_session_history,
    input_messages_key="input",
    history_messages_key="history"
)

# ------------------------
# Web Search Function
# ------------------------
def web_search(query):
    with DDGS() as ddgs:
        results = ddgs.text(query, max_results=3)
        text_results = "\n".join([r["body"] for r in results])
    return text_results

# ------------------------
# Chat State
# ------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# ------------------------
# User Input
# ------------------------
if user_input := st.chat_input("Ask me anything..."):

    st.session_state.messages.append({"role": "user", "content": user_input})

    with st.chat_message("user"):
        st.markdown(user_input)

    # Detect if search is needed
    if any(keyword in user_input.lower() for keyword in
           ["latest", "today", "news", "current", "weather"]):

        search_results = web_search(user_input)
        final_input = f"Use this real-time web data to answer:\n{search_results}\n\nQuestion: {user_input}"
    else:
        final_input = user_input

    with st.chat_message("assistant"):
        response = conversation.invoke(
            {"input": final_input},
            config={"configurable": {"session_id": "default"}}
        )

        st.markdown(response)

    st.session_state.messages.append({"role": "assistant", "content": response})
