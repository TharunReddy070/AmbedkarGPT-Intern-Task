# AmbedkarGPT-Intern-Task

A Q&A system that answers questions based on Dr. B.R. Ambedkar's speech using RAG (Retrieval Augmented Generation).

## Setup

### 1. Install Ollama

Download and install Ollama from https://ollama.ai/download

Then pull the Mistral model:
```bash
ollama pull mistral
```

### 2. Create Virtual Environment

```bash
python -m venv venv
```

Activate it:
- **Windows**: `.\venv\Scripts\Activate.ps1`
- **Linux/Mac**: `source venv/bin/activate`

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

## Running the Program

```bash
python main.py
```

The program will:
1. Load and process the speech text
2. Create embeddings and store them in ChromaDB
3. Start an interactive Q&A session

Type your questions and press Enter. Type `exit` to quit.

## Example Usage

```
Chunks created: 4
Ask questions about the speech (type 'exit' to quit).

Question: who is rohit sharma?

Answer: I cannot answer based on the provided speech as it does not contain 
any information about Rohit Sharma.

Question: Why does he say caste requires overthrowing the authority of the shastras?

Answer: He suggests that as long as people believe in the sanctity (holiness) 
of the shastras, they will never be able to get rid of caste because the 
shastras uphold and justify the caste system. Therefore, overthrowing their 
authority is necessary for social reform to eliminate caste.

Question: exit
```

**Note**: The system correctly answers questions based on the speech content and refuses to answer out-of-context questions. This accuracy is achieved through proper configuration (temperature=0.1, k=1 retrieval, custom prompt).

## How It Works

1. **Load Text**: Reads the speech from `speech.txt`
2. **Split into Chunks**: Divides text into 250-character chunks with 40-character overlap
3. **Create Embeddings**: Converts chunks to vectors using HuggingFace all-MiniLM-L6-v2 model
4. **Store in ChromaDB**: Saves embeddings in local vector database
5. **Answer Questions**: 
   - Converts your question to an embedding
   - Retrieves the most relevant chunk (k=1)
   - Sends chunk to Mistral LLM as context
   - Generates answer based only on that context
   - Returns "I cannot answer" for out-of-context questions

## Files

- `main.py` - Main program
- `speech.txt` - Dr. Ambedkar's speech
- `requirements.txt` - Python dependencies
- `chroma_db/` - Vector database (auto-generated)

## Troubleshooting

**Ollama connection error**: Make sure Ollama is running (`ollama serve`)

**Model not found**: Run `ollama pull mistral`

**Import errors**: Activate virtual environment and reinstall dependencies
