"""
Report Models
=============
Pydantic schemas for the Report generation API.
"""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class ReportGenerateRequest(BaseModel):
    type: str  # performance, tax, risk, strategy
    period: str  # daily, weekly, monthly, custom
    format: str = "preview"  # preview, pdf, excel, csv
    start_date: Optional[str] = None
    end_date: Optional[str] = None


class ReportResponse(BaseModel):
    type: str
    period: str
    summary: Dict[str, Any]
    table: Optional[List[Dict[str, Any]]] = None
    text: Optional[str] = None
    timestamp: str
