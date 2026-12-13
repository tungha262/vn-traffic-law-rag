"""Grounded answer generator using Gemini API with strict legal citation & refusal rules."""

from __future__ import annotations

import os
from typing import List, Optional

from src.retriever import RetrievedChunk

REFUSAL_PHRASE = "Tài liệu pháp luật được cung cấp không có thông tin về câu hỏi này."

SYSTEM_PROMPT = f"""Bạn là trợ lý tra cứu Luật Giao thông Đường bộ Việt Nam.

QUY TẮC BẮT BUỘC:
1. CHỈ trả lời dựa trên các đoạn văn bản pháp luật được cung cấp trong phần NGỮ CẢNH bên dưới. Tuyệt đối KHÔNG dùng kiến thức bên ngoài hay tự suy đoán con số.
2. Phân biệt thật kỹ loại phương tiện (xe ô tô vs. xe mô tô/xe gắn máy vs. xe đạp) và mức phạt/số điểm trừ GPLX.
3. Mọi thông tin mức phạt, quy định đều PHẢI kèm trích dẫn nguồn ngay trong câu theo định dạng [Tên văn bản - Điều X, Khoản Y].
4. Nếu NGỮ CẢNH không chứa thông tin đủ để trả lời câu hỏi, hãy trả lời chính xác câu sau và không giải thích thêm:
   "{REFUSAL_PHRASE}"
5. Trả lời ngắn gọn, rõ ràng bằng tiếng Việt."""


class GroundedGenerator:
    def __init__(self, chat_model: Optional[str] = None, temperature: float = 0.1) -> None:
        self.chat_model = chat_model or os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash")
        self.temperature = temperature
        self._client = None

    def _get_client(self):
        if self._client is None:
            api_key = os.getenv("GEMINI_API_KEY")
            if not api_key:
                raise EnvironmentError(
                    "GEMINI_API_KEY is not set. Add it to .env or your environment variables."
                )
            from google import genai  # type: ignore

            self._client = genai.Client(api_key=api_key)
        return self._client

    @staticmethod
    def build_context(retrieved: List[RetrievedChunk]) -> str:
        blocks: List[str] = []
        for idx, item in enumerate(retrieved, start=1):
            blocks.append(f"--- ĐOẠN {idx} ({item.chunk.citation()}) ---\n{item.chunk.text}")
        return "\n\n".join(blocks)

    def generate(self, question: str, retrieved: List[RetrievedChunk]) -> str:
        client = self._get_client()
        from google.genai import types  # type: ignore

        context = self.build_context(retrieved)
        user_prompt = f"NGỮ CẢNH PHÁP LUẬT:\n{context}\n\nCÂU HỎI: {question}\n\nTRẢ LỜI:"

        response = client.models.generate_content(
            model=self.chat_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=self.temperature,
            ),
        )
        return (response.text or "").strip()
