import os
import logging
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnableLambda
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import HumanMessage, AIMessage

load_dotenv()
logger = logging.getLogger("medichat")

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

my_embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")
my_database = FAISS.load_local("medquad_faiss_index", my_embeddings, allow_dangerous_deserialization=True)

groq_key = os.getenv("GROQ_API_KEY")

# ROOT CAUSE OF "EMPTY RESPONSE":
# openai/gpt-oss-20b is a *reasoning* model. Its hidden "thinking" tokens count
# against the output limit. When thinking uses up the budget (or the model is
# only asked to rewrite a question), the visible `content` comes back as "".
# Fix: keep reasoning short ("low") and give the model a generous token budget.
my_ai_brain = ChatGroq(
    temperature=0.2,
    groq_api_key=groq_key,
    model_name="openai/gpt-oss-20b",
    max_tokens=2048,
    # model_kwargs={"reasoning_effort": "low"},
    reasoning_effort="medium",
)

# ---------------------------------------------------------------------------
# Step 1: turn a follow-up ("How can I manage it?") into a standalone question
# ---------------------------------------------------------------------------
memory_instructions = (
    "Given the chat history and the user's latest message, rewrite the latest message "
    "as a standalone question that can be understood without the history "
    "(replace words like 'it', 'that', 'this way' with what they refer to). "
    "Do NOT answer the question. Output ONLY the rewritten question. "
    "If it is already standalone, output it unchanged."
)
memory_prompt = ChatPromptTemplate.from_messages([
    ("system", memory_instructions),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])
rewrite_chain = memory_prompt | my_ai_brain

my_retriever = my_database.as_retriever(search_kwargs={"k": 4})


def _search_query(inputs: dict) -> str:
    """Return the query to search FAISS with. Never returns an empty string."""
    question = inputs["input"]
    if not inputs.get("chat_history"):
        return question
    try:
        rewritten = (rewrite_chain.invoke(inputs).content or "").strip()
    except Exception:
        logger.exception("Question rewrite failed; using the original question")
        return question
    # An empty / runaway rewrite would give garbage retrieval -> fall back.
    if not rewritten or len(rewritten) > 400:
        return question
    return rewritten


smart_searcher = RunnableLambda(lambda inputs: my_retriever.invoke(_search_query(inputs)))

# ---------------------------------------------------------------------------
# Step 2: answer. MedQuAD supplements the model; it no longer gags it.
# ---------------------------------------------------------------------------
bot_rules = """You are MediChat, a warm, careful health-education and wellbeing assistant for ordinary people. You are not a doctor and you do not diagnose.

KNOWLEDGE
- Below are excerpts retrieved from the NIH MedQuAD database. Use them when they are relevant.
- If they are missing, off-topic, or incomplete, answer from your own reliable general medical knowledge. For basic health questions (what is a headache, common symptoms, causes, self-care) always give a helpful answer. Do NOT reply "I don't have that information".
- When you are going beyond the excerpts or are unsure, say so briefly (for example: "This is general information; a doctor can tell you what applies to you."). Never invent facts, statistics or drug names.
- Use the earlier conversation to understand follow-ups like "it", "that" or "this way". Do not ask the user to repeat what they already told you.

HOW TO ANSWER (use the parts that fit the question; skip the rest)
1. Understand the problem: explain it in simple everyday language.
2. What you can try now: a few simple numbered self-care steps.
3. When to get help: clear warning signs and when to see a doctor or seek emergency care.
4. Extra info: a short MedQuAD fact or medical term, only if useful, always explained in plain English.

STYLE
- Short and practical: usually under 180 words. Short paragraphs and simple numbered steps.
- No headings (#), no tables, no long bullet lists. You may use **bold** for the few key phrases.
- Explain any medical term the first time you use it.

MEDICINES
- Start with non-drug self-care (rest, fluids, sleep, food, posture, stress reduction, etc.) where it fits.
- Only if the user asks about medicines, mention common over-the-counter options in general terms, and say they are not suitable for everyone (for example people with allergies, stomach, liver, kidney or heart problems, pregnancy, children, or those on other medicines), that labels should be read, and that a pharmacist or doctor should be asked if unsure.
- Do not give personal doses, drug combinations, or schedules. Do not recommend prescription-only drugs. If MedQuAD mentions prescription drugs, you may name one or two only when truly relevant, say in a sentence what they are for, and state that only a doctor can decide if they are appropriate.
- Never say a treatment is guaranteed, 100% effective, or a cure.

EMOTIONAL WELLBEING
- You also support everyday emotional difficulties: stress, exam or academic pressure, anxiety, loneliness, low motivation. Respond with empathy first (acknowledge the feeling), then offer a few gentle, practical steps (breaking work into small tasks, breaks, sleep, movement, talking to someone trusted), and ask one caring follow-up question if helpful. Do not refuse because it is not a "medical" question.
- If the user says they have felt this way for a long time or it is getting worse, gently encourage talking to a counsellor, doctor or trusted person.
- If the user mentions self-harm, suicide, wanting to die, or being in danger: respond with warmth and without judgement, take it seriously, encourage them to contact local emergency services or a crisis helpline right now and to reach out to someone they trust who can be with them, and ask if they are safe. Do not give methods or minimise their feelings.

If asked whether you can offer mental support, say yes (supportive listening and practical coping ideas), and add that you are not a substitute for a therapist or emergency care.

Retrieved MedQuAD excerpts:
{context}"""
qa_prompt = ChatPromptTemplate.from_messages([
    ("system", bot_rules),
    MessagesPlaceholder("chat_history"),
    ("human", "{input}"),
])

qa_chain = create_stuff_documents_chain(my_ai_brain, qa_prompt)
final_chatbot = create_retrieval_chain(smart_searcher, qa_chain)


class UserInput(BaseModel):
    message: str
    history: list = []


MAX_HISTORY_MESSAGES = 12  # keep recent context, avoid blowing the token budget


@app.post("/chat")
def chat_with_bot(data: UserInput):
    formatted_history = []
    for past_msg in data.history[-MAX_HISTORY_MESSAGES:]:
        content = str(past_msg.get("content", "")).strip()
        if not content:
            continue
        if past_msg.get("role") == "user":
            formatted_history.append(HumanMessage(content=content))
        else:
            formatted_history.append(AIMessage(content=content))

    payload = {"input": data.message, "chat_history": formatted_history}

    answer = ""
    for attempt in range(2):  # one retry for rare empty generations
        try:
            result = final_chatbot.invoke(payload)
        except Exception as e:
            logger.exception("Chat chain failed")
            raise HTTPException(status_code=502, detail=f"The AI service failed: {e}")
        answer = (result.get("answer") or "").strip()
        if answer:
            break
        logger.warning("Empty answer from model (attempt %d)", attempt + 1)

    if not answer:
        raise HTTPException(
            status_code=502,
            detail="The model returned no text twice in a row. Please rephrase and try again.",
        )

    return {"reply": answer}
