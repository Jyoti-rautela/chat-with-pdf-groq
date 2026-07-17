import streamlit as st
import pickle
import os
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# --- 1. SIDEBAR CONFIGURATION ---
with st.sidebar:
    model_choice = st.selectbox(
        "Choose a model:",
        ["llama-3.3-70b-versatile",
        "llama-3.1-8b-instant"]
    )

    st.title('LLM ChatApp')
    st.markdown('''
    ## About
    This app is an LLM-powered chatbot built using:
    - **Streamlit** (Web Framework)
    - **Langchain** (AI Framework)
    - **HuggingFace** (embeddings)
    - **Groq** (Cloud LLM)
    ''')
    st.divider()
    st.write('MADE BY ZOE')
    # st.info("Powered by Groq - Lightning fast responses!")

def main():

    if "messages" not in st.session_state:
        st.session_state.messages = []

    # --- 2. MAIN HEADER ---
    st.header("Chat with PDF (Using Groq)")
    st.subheader("Upload a PDF and ask questions about it!")

    # Load environment variables
    load_dotenv()

    # Check if API key exists
    if not os.getenv("GROQ_API_KEY"):
        st.error("GROQ_API_KEY not found!")
        st.warning("Setup Instructions:")
        with st.expander("Click to see setup steps"):
            st.write("""
            1. Go to https://console.groq.com
            2. Create a free account
            3. Generate an API key
            4. Create a `.env` file in your project folder with:
               ```
               GROQ_API_KEY=gsk_your_actual_key_here
               ```
            5. Save and reload this app
            """)
        st.stop()

    # --- 3. FILE UPLOADER ---
    pdf = st.file_uploader("Upload your PDF", type='pdf')

    if pdf is not None:
        st.success(f"File uploaded: {pdf.name}")
        store_name = pdf.name[:-4]

        # --- 4. CLEANUP ---
        if os.path.exists(f"{store_name}.pkl"):
            os.remove(f"{store_name}.pkl")

        # --- 5. TEXT EXTRACTION ---
        # st.info("Extracting text from PDF...")
        pdf_reader = PdfReader(pdf)
        text = ""
        
        for page_num, page in enumerate(pdf_reader.pages):
            extracted = page.extract_text()
            if extracted:
                text += extracted

        if not text.strip():
            st.error("No readable text found in PDF. Try another PDF.")
            st.stop()

        # st.success(f"Extracted text from {len(pdf_reader.pages)} pages")

        # --- 6. TEXT CHUNKING ---
        # st.info("Splitting text into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )
        chunks = text_splitter.split_text(text=text)
        # st.info(f"Created {len(chunks)} text chunks")

        # --- 7. EMBEDDINGS ---
        # st.info("Loading embeddings model...")
        with st.spinner("Loading embeddings..."):
            embeddings = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2"
            )
        # st.success("Embeddings loaded!")

        # --- 8. VECTOR STORE ---
        # st.info("Creating vector store...")
        with st.spinner("Creating vector store..."):
            VectorStore = FAISS.from_texts(chunks, embedding=embeddings)
        # st.success("Vector store created!")

        # --- 9. LOCAL SAVING ---
        with open(f"{store_name}.pkl", "wb") as f:
            pickle.dump(VectorStore, f)
        # st.success("Embeddings saved locally!")

        st.divider()

        user_ques = st.text_input("❓ Ask a question about your PDF:")

        # --- 10. USER INPUT ---
        if user_ques:
            # Save user question
            st.session_state.messages.append(("user", user_ques))

        # Search relevant chunks
            docs = VectorStore.similarity_search(user_ques)
            
            # st.success(f"Found {len(docs)} relevant chunks")

            # --- 11. INITIALIZE GROQ LLM ---
            try:
                # st.info("Connecting to Groq API...")
                llm = ChatGroq(
                    model=model_choice,
                    temperature=0.7,
                    groq_api_key=os.getenv("GROQ_API_KEY")
                )

                # st.success("Connected to Groq!")
            except Exception as e:
                st.error(f"Error connecting to Groq: {e}")
                st.error("Check your GROQ_API_KEY in the .env file")
                st.stop()

            # --- 12. GENERATE ANSWER (SIMPLE METHOD) ---
            with st.spinner("Groq is thinking ..."):
                try:
                    # Combine the documents
                    context = "\n\n".join([doc.page_content for doc in docs])
                    
                    # Create prompt directly (no PromptTemplate needed)
                    full_prompt = f"""You are a helpful assistant. Answer the question based on the provided context.

Context:
{context}

Question: {user_ques}

Answer:"""
                    
                    # Get answer from Groq
                    response = llm.invoke(full_prompt)
                    
                    # Extract text from response
                    answer_text = response.content if hasattr(response, 'content') else str(response)

                    #  BOT MESSAGE
                    st.session_state.messages.append(("bot", answer_text))

                    # CLEAR INPUT 
                    st.session_state.input = ""

                    st.divider()
                    st.subheader("Answer:")
                    st.write(answer_text)
                    
                    # Add success message
                    st.success("Response generated successfully!")

                except Exception as e:
                    st.error(f"Error generating answer: {e}")
                    st.error(f"Details: {str(e)}")

                 # --- CHAT HISTORY DISPLAY ---
                st.divider()
                st.subheader("Chat History")

                for role, msg in st.session_state.messages:
                    if role == "user":
                        st.markdown(f"Your Question:{msg}")
                    else:
                        st.markdown(f"Bot Answer: {msg}")
                   

if __name__ == "__main__":
    st.set_page_config(
        page_title="PDF Chat with Groq",
        # page_icon="💬",
        # layout="wide"
    )
    main()