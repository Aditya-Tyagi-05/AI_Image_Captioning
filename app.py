import os
import base64
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv

load_dotenv()

def encode_image(image_path: str) -> str:
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")

def generate_caption(image_path: str, prompt: str = "Describe this image in detail.") -> str:
    google_api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not google_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY or GEMINI_API_KEY is not set. Add one to your environment or .env file."
        )

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=google_api_key,
        temperature=0.7,
    )

    image_data = encode_image(image_path)
    
    message = HumanMessage(
        content=[
            {
                "type": "image_url",
                "image_url": f"data:image/jpeg;base64,{image_data}",
            },
            {
                "type": "text",
                "text": prompt,
            },
        ]
    )

    response = llm.invoke([message])
    content = response.content
    if isinstance(content, str):
        return content
    return str(content)


# Usage
if __name__ == "__main__":
    caption = generate_caption("photo.jpg")
    print(caption)