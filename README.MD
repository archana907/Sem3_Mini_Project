# MediChat – AI-Powered Medical Chatbot

MediChat is an AI-powered medical chatbot designed to provide accessible health information, medical guidance, and general mental-wellness support.

It uses a Groq-powered Large Language Model (LLM), LangChain, Hugging Face embeddings, and FAISS-based vector search to generate informative and context-aware responses using the MedQuAD medical knowledge base.

## Features

- **Medical Assistance:** Answers general health-related questions and explains medical conditions, symptoms, and treatments.
- **Mental Wellness Support:** Provides empathetic responses, general advice, and emotional support.
- **Contextual Conversations:** Maintains conversation history to understand relevant follow-up questions.
- **Retrieval-Augmented Generation (RAG):** Uses FAISS and the MedQuAD dataset to retrieve relevant medical information.
- **AI-Powered Responses:** Uses Groq API for LLM inference.
- **Interactive Frontend:** Provides a user-friendly chatbot interface.

## Technologies Used

- Python 3.12
- FastAPI
- LangChain
- Groq API
- Hugging Face Sentence Transformers
- FAISS
- HTML, CSS and JavaScript
- MedQuAD Dataset

## Prerequisites

Before running the project, ensure you have:

- Python 3.12 installed.
- A Groq API key.
- Git (optional).
- An active internet connection.

## Installation and Setup

### 1. Clone the repository

```cmd
git clone <YOUR_REPOSITORY_URL>
```

Navigate into the project directory:

```cmd
cd MediChat
```

Alternatively, extract the downloaded project ZIP and open CMD inside the extracted folder.

### 2. Create a virtual environment

```cmd
python -m venv venv
```

Activate the virtual environment:

```cmd
venv\Scripts\activate
```

Verify your Python version:

```cmd
python --version
```

Ensure Python 3.12 is being used.

### 3. Install dependencies

Upgrade pip:

```cmd
python -m pip install --upgrade pip
```

Install the required packages:

```cmd
pip install -r requirements.txt
```

### 4. Configure the Groq API

MediChat uses Groq to generate AI-powered responses.

1. Visit https://console.groq.com/
2. Sign in or create an account.
3. Navigate to the API Keys section.
4. Generate a new API key.

Create a `.env` file in the project's root directory.

Add the following:

```env
GROQ_API_KEY=your_groq_api_key_here
```

Replace `your_groq_api_key_here` with your actual API key.

Alternatively, copy `.env.example` to `.env` and fill in the required values.

**Important:** Never share your API key or upload your `.env` file to GitHub.

### 5. Generate the FAISS vector database

The FAISS index is not included in the GitHub repository because of its file size.

You must generate it locally before running MediChat.

Ensure that `medquad.csv` is present in the project directory, then execute:

```cmd
python process_medquad.py
```

This script processes the MedQuAD dataset, generates embeddings, and creates the FAISS vector database required by the chatbot.

Once processing is complete, a `medquad_faiss_index` directory should appear in your project folder.

**Important:**
- Run `process_medquad.py` only once during the initial setup.
- You do not need to regenerate the index every time you launch MediChat.
- Run the script again only if you delete the existing index or modify the dataset and need to rebuild it.
- The initial processing may take some time depending on your system and internet connection.

### 6. Project Structure

After completing the setup, your project directory should look like this:

```text
MediChat/
│
├── .env.example            # Environment variable template
│
├── api.py                  # FastAPI backend and chatbot logic
├── process_medquad.py      # MedQuAD processing and indexing
├── index.html              # Chatbot frontend
├── style.css               # Frontend styling
├── medquad.csv             # Medical question-answer dataset
├── requirements.txt        # Python dependencies
└── README.md               # Project documentation
```

The `venv/` and `.env` files are created locally and should not be uploaded to GitHub.

### 7. Start the application

Ensure that:

- Your virtual environment is activated.
- Your `.env` file contains a valid Groq API key.
- The `medquad_faiss_index` directory has been generated successfully.

Run:

```cmd
python -m uvicorn api:app --reload
```

Once the server starts successfully, open your browser and navigate to:

**MediChat Application:**

http://127.0.0.1:8000/

**FastAPI Documentation:**

http://127.0.0.1:8000/docs

Keep the terminal running while using the application.

To stop the server, press `CTRL + C`.

## Troubleshooting

| Problem | Suggested solution |
|---|---|
| `ModuleNotFoundError` | Activate the virtual environment and install dependencies again. |
| Groq API authentication error | Verify the API key in `.env`. |
| Model not found | Check whether the configured Groq model is currently supported. |
| FAISS index not found | Run `python process_medquad.py` to generate the index. |
| Connection refused | Ensure the Uvicorn server is running. |
| Port already in use | Stop the existing server or use another available port. |

## Medical Disclaimer

MediChat is intended for educational and informational purposes only. Its AI-generated responses should not be considered a substitute for professional medical diagnosis, treatment, or advice.

Always consult a qualified healthcare professional for medical concerns. Do not rely solely on chatbot responses for medication decisions or emergency situations.

## Author

Developed as an academic mini-project to explore Large Language Models, Retrieval-Augmented Generation, and conversational AI in healthcare information systems.