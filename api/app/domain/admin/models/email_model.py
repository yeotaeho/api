from typing import Optional

from pydantic import BaseModel, EmailStr, Field


class EmailRequest(BaseModel):
    """이메일 요청 모델 - 발송 및 스팸 필터링에 사용."""

    to: Optional[EmailStr] = Field(None, description="수신자 이메일 주소 (발송 시 필수)")
    from_: Optional[EmailStr] = Field(None, alias="from", description="발신자 이메일 주소")
    subject: str = Field(..., description="이메일 제목")
    body: Optional[str] = Field(None, description="이메일 본문")
    sender: Optional[str] = Field(None, description="발신자 (스팸 필터링용, from_과 별도)")
    cc: Optional[list[EmailStr]] = Field(default_factory=list, description="참조 수신자 목록")
    bcc: Optional[list[EmailStr]] = Field(default_factory=list, description="숨은 참조 수신자 목록")
    attachments: Optional[list[str]] = Field(default_factory=list, description="첨부파일 목록")
    received_at: Optional[str] = Field(None, description="수신 시간 (스팸 필터링용)")

    class Config:
        populate_by_name = True

