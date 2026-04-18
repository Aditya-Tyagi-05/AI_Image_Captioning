import base64
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

STYLES = {
    "descriptive":   "Describe this image clearly in 2-3 sentences.",
    "creative":      "Write a vivid, poetic caption for this image.",
    "technical":     "Analyze the composition, lighting, and photography technique.",
    "social":        "Write a fun Instagram caption with 4-5 hashtags.",
    "seo":           "Write SEO-friendly alt text under 125 characters.",
    "accessibility": "Describe every detail so a visually impaired person can understand it.",
    "storytelling":  "Write a short 3-sentence story inspired by this image.",
    "professional":  "Write a formal caption suitable for a business report.",
}


async def generate_caption(image_bytes: bytes, media_type: str, style: str) -> str:
    # Step 1: Convert image to base64
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

    # Step 2: Pick the prompt for the chosen style
    prompt = STYLES.get(style, STYLES["descriptive"])

    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not google_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY or GEMINI_API_KEY is not set. Add one to your environment or .env file."
        )

    # Step 3: Set up Gemini model via LangChain
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0.7,
        google_api_key=google_api_key,
    )
    # Step 4: Build the message (image + text prompt)
    message = HumanMessage(
        content=[
            {
                "type": "image_url",
                "image_url": f"data:{media_type};base64,{image_b64}",
            },
            {
                "type": "text",
                "text": prompt,
            },
        ]
    )

    # Step 5: Send to Gemini and return the result
    response = await llm.ainvoke([message])
    content = response.content
    if isinstance(content, str):
        return content
    return str(content)