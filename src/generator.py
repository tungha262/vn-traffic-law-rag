"""Grounded answer generator using Gemini API with strict legal citation & refusal rules."""

from __future__ import annotations

import os
import re
import time
from typing import List, Optional

from src.retriever import RetrievedChunk

REFUSAL_PHRASE = "Tài liệu pháp luật được cung cấp không có thông tin về câu hỏi này."

SYSTEM_PROMPT = f"""Bạn là trợ lý tra cứu Luật Giao thông Đường bộ Việt Nam.

QUY TẮC BẮT BUỘC:
1. CHỈ trả lời dựa trên các đoạn văn bản pháp luật được cung cấp trong phần NGỮ CẢNH bên dưới. Tuyệt đối KHÔNG dùng kiến thức bên ngoài hay tự suy đoán con số.
2. Cho phép đối chiếu cách gọi thông thường của người dân với thuật ngữ pháp lý tương đương có trong NGỮ CẢNH (ví dụ: "vượt đèn đỏ" tương ứng với "không chấp hành hiệu lệnh của đèn tín hiệu giao thông", "uống bia/rượu" tương ứng với "có nồng độ cồn"). Nếu NGỮ CẢNH có thông tin một phần (ví dụ có mức phạt tiền nhưng chưa có số điểm trừ GPLX), hãy trả lời chính xác phần có trong NGỮ CẢNH và nêu rõ phần chưa có thông tin.
3. Phân biệt thật kỹ loại phương tiện (xe ô tô vs. xe mô tô/xe gắn máy vs. xe đạp) và mức phạt/số điểm trừ GPLX.
4. Mọi thông tin mức phạt, quy định đều PHẢI kèm trích dẫn nguồn ngay trong câu theo định dạng [Tên văn bản - Điều X, Khoản Y].
5. Nếu NGỮ CẢNH hoàn toàn không chứa thông tin liên quan đến câu hỏi, hãy trả lời chính xác câu sau và không giải thích thêm:
   "{REFUSAL_PHRASE}"
6. Trả lời ngắn gọn, rõ ràng bằng tiếng Việt."""


class GroundedGenerator:
    def __init__(
        self,
        chat_model: Optional[str] = None,
        fallback_model: str = "gemini-2.5-flash",
        temperature: float = 0.1,
    ) -> None:
        self.chat_model = chat_model or os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
        self.fallback_model = fallback_model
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

        models_to_try = [self.chat_model]
        if self.fallback_model and self.fallback_model != self.chat_model:
            models_to_try.append(self.fallback_model)

        last_err: Optional[Exception] = None
        for model_name in models_to_try:
            for attempt in range(4):
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=SYSTEM_PROMPT,
                            temperature=self.temperature,
                        ),
                    )
                    return (response.text or "").strip()
                except Exception as exc:
                    last_err = exc
                    err_str = str(exc)
                    if "503" in err_str or "429" in err_str or "UNAVAILABLE" in err_str:
                        m = re.search(r"retry in (\d+(?:\.\d+)?)s", err_str, re.I)
                        wait_sec = int(float(m.group(1))) + 2 if m else min(12, 2 ** (attempt + 1))
                        print(f"[LLM {model_name} retry {attempt + 1}/3] {err_str[:80]}... waiting {wait_sec}s")
                        time.sleep(wait_sec)
                    else:
                        raise
            print(f"[LLM] Switching from {model_name} to fallback model...")

        assert last_err is not None
        raise last_err
