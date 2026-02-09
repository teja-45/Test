#Saiteja Garepalli's Movies Chatbot
from langchain_ollama import ChatOllama,OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.chat_history import InMemoryChatMessageHistory
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
import gradio as gr
import uuid
from dotenv import load_dotenv

load_dotenv(override=True)

loader=PyPDFLoader("movies_trivia.pdf")
documents=loader.load()
text_splitter=CharacterTextSplitter(
                chunk_size=150,
                chunk_overlap=20,)
chunks = text_splitter.split_documents(documents)

vector_store = Chroma(
                embedding_function=OllamaEmbeddings(model="granite-embedding:latest"),
                persist_directory='movie_chroma_db',
                collection_name='movie_trivia')


if len(vector_store.get()["ids"]) == 0:
    vector_store.add_documents(chunks)

# Initialize chat history store
store = {}

def get_session_history(session_id):
    if session_id not in store:
        store[session_id] = InMemoryChatMessageHistory()
    return store[session_id]

# Function to handle user input and generate a response
def chatbot(user_input, history_state, session_id, temperature):
    if not user_input or user_input.strip() == "":
        error_message = "Please enter a valid question!"
        if history_state is None:
            history_state = []
        history_state.append({"role": "user", "content": user_input})
        history_state.append({"role": "assistant", "content": error_message})
        # Display full history in reverse chronological order (latest to oldest)
        return history_state[::-1], history_state, session_id, "", f"Current temperature: {temperature}"

    llm = ChatOllama(
        model="llama3.2:latest",
        temperature=temperature
    )
    rephrase_system_prompt = (
    "Given a chat history and the latest user question "
    "which might reference context in the chat history, "
    "formulate a standalone question which can be understood "
    "without the chat history. Do NOT answer the question, "
    "just reformulate it if needed and otherwise return it as is."
    )
    rephrase_prompt = ChatPromptTemplate.from_messages([
    ("system", rephrase_system_prompt),
    MessagesPlaceholder("history"),
    ("human", "{input}"),
    ])

    retriever = vector_store.as_retriever(search_kwargs={"k": 5})

    history_aware_retriever = create_history_aware_retriever(
    llm, retriever, rephrase_prompt
    )

    answer_system_prompt = (
    "You are a movie trivia expert. Use the following pieces of retrieved context "
    "to answer the question. If you don't know the answer, say that you "
    "don't know."
    "{context}"
    )

    answer_prompt = ChatPromptTemplate.from_messages([
    ("system", answer_system_prompt),
    MessagesPlaceholder("history"), # Uses history to maintain conversation flow
    ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, answer_prompt)

    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

    conversational_rag_chain = RunnableWithMessageHistory(
    rag_chain,
    get_session_history=get_session_history,
    input_messages_key="input",
    history_messages_key="history",
    output_messages_key="answer"
    )


    response = conversational_rag_chain.invoke(
        {"input": user_input},
        config={"configurable": {"session_id": session_id}}
    )
    formatted_response = response["answer"] if "answer" in response else str(response)
    
    if history_state is None:
        history_state = []
    history_state.append({"role": "user", "content": user_input})
    history_state.append({"role": "assistant", "content": formatted_response})

    # Display full history in reverse chronological order (latest to oldest)
    return history_state[::-1], history_state, session_id, "", f"Current temperature: {temperature}"


def clear_history(session_id):
    # Clear the session history from the store
    if session_id in store:
        store[session_id].clear()
    # Reset history_state, session_id, input_box, chatbot display, and temperature display
    return [], None, str(uuid.uuid4()), "", "Current temperature: 0.7"

# Set up the Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("## Hello, I am MovieBot, your movie trivia expert. Ask me anything about films!")
    history_state = gr.State(value=None)
    session_id = gr.State(value=str(uuid.uuid4()))
    temperature = gr.State(value=0.7)
    
    input_box = gr.Textbox(label="Ask a question", placeholder="Type your question here...")
    temperature_display = gr.Textbox(label="Temperature Status", interactive=False)
    temperature_slider = gr.Slider(
        minimum=0.0,
        maximum=1.0,
        value=0.7,
        label="Temperature (controls response creativity)",
        step=0.1
    )
    with gr.Row():
        submit_button = gr.Button("Submit")
        clear_button = gr.Button("Clear History")

    chatbot_display = gr.Chatbot(label="Conversation History", height=400)

    submit_button.click(
        fn=chatbot,
        inputs=[input_box, history_state, session_id, temperature_slider],
        outputs=[chatbot_display, history_state, session_id, input_box, temperature_display]
    )
    clear_button.click(
        fn=clear_history,
        inputs=[session_id],
        outputs=[chatbot_display, history_state, session_id, input_box, temperature_display]
    )

# Launch the Gradio app
demo.launch()