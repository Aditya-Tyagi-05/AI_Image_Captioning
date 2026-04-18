from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

try:
	from .captioner import STYLES, generate_caption
except ImportError:
	from captioner import STYLES, generate_caption


app = FastAPI(title="AI Image Captioning API", version="1.0.0")

# Allow local frontend access during development.
app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict:
	return {"status": "ok"}


@app.post("/caption")
async def caption(file: UploadFile = File(...), style: str = Form("descriptive")) -> dict:
	if not file.content_type or not file.content_type.startswith("image/"):
		raise HTTPException(status_code=400, detail="Only image files are supported.")

	image_bytes = await file.read()
	if not image_bytes:
		raise HTTPException(status_code=400, detail="Uploaded file is empty.")

	try:
		caption_text = await generate_caption(
			image_bytes=image_bytes,
			media_type=file.content_type,
			style=style,
		)
	except Exception as exc:
		raise HTTPException(status_code=500, detail=f"Caption generation failed: {exc}")

	return {
		"caption": caption_text,
		"style": style if style in STYLES else "descriptive",
		"filename": file.filename,
	}
