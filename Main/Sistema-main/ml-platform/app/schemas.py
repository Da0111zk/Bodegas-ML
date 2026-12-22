from typing import Literal
from pydantic import BaseModel, Field

class DemandRequest(BaseModel):
    producto_id: int = Field(gt=0)
    bodega_id: int = Field(gt=0)
    horizonte_dias: Literal[7, 30] = 7
    fecha_inicio: str | None = None

class ReplenishmentRequest(BaseModel):
    producto_id: int = Field(gt=0)
    bodega_id: int = Field(gt=0)
    fecha_inicio: str | None = None

class AssistantRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)
