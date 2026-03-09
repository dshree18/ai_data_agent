import os
from dotenv import load_dotenv

load_dotenv()

def get_llm(provider: str, model: str = None, temperature: float = 0.0):

    if provider == "groq":
        from langchain_groq import ChatGroq
        chosen_model = model or os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
        return ChatGroq(
            model=chosen_model,
            temperature=temperature,
            api_key=os.getenv("GROQ_API_KEY"),
            max_tokens=8000,
        )

    if provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        chosen_model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
        return ChatGoogleGenerativeAI(
            model=chosen_model,
            temperature=temperature,
            google_api_key=os.getenv("GEMINI_API_KEY"),
            convert_system_message_to_human=True,
        )

    if provider == "huggingface":
        from langchain_openai import ChatOpenAI
        chosen_model = model or os.getenv("HF_MODEL", "google/gemma-2b-it")
        return ChatOpenAI(
            model=chosen_model,
            temperature=temperature,
            api_key=os.getenv("HF_TOKEN"),
            base_url="https://router.huggingface.co/v1",
            max_tokens=4000,
        )

    raise ValueError(f"Unsupported provider: {provider}. Choose from: groq, gemini, huggingface")