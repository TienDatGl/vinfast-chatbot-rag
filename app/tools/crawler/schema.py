from __future__ import annotations
from dataclasses import dataclass
from pydantic import BaseModel, Field
from typing import Optional, List, Literal

@dataclass
class Manifest:
    model: str
    url: str
    saved_text: str | None = None
    pdfs: list[str] | None = None
    pdf_texts: list[str] | None = None
    pdf_ocr: list[str] | None = None
    ok: bool = False
    error: str | None = None

    def __post_init__(self):
        if self.pdfs is None:
            self.pdfs = []
        if self.pdf_texts is None:
            self.pdf_texts = []
        if self.pdf_ocr is None:
            self.pdf_ocr = []


class SourceRef(BaseModel):
    id: str
    file: Optional[str] = None
    spans: Optional[str] = None 

class SpecItem(BaseModel):
    key: str
    value: Optional[str | float | int] = None
    unit: Optional[str] = None
    source_id: str

class FeatureItem(BaseModel):
    title: str
    desc: str
    source_id: str
    category: Optional[Literal[
        "exterior","interior","safety","adas","infotainment","comfort","connectivity","other"
    ]] = "other"

class Warranty(BaseModel):
    years: Optional[int] = None
    kms: Optional[int] = None
    source_id: Optional[str] = None

class FAQ(BaseModel):
    q: str
    a: str
    source_id: str

class Dimensions(BaseModel):
    length_mm: Optional[int] = None
    width_mm: Optional[int] = None
    height_mm: Optional[int] = None
    wheelbase_mm: Optional[int] = None
    ground_clearance_mm: Optional[int] = None
    source_id: Optional[str] = None

class Performance(BaseModel):
    power_kw: Optional[float] = None
    power_hp: Optional[int] = None
    torque_nm: Optional[int] = None
    drive_modes: Optional[List[Literal["ECO","NORMAL","SPORT"]]] = None
    drivetrain: Optional[Literal["FWD","RWD","AWD"]] = None
    source_id: Optional[str] = None

class RangeCharging(BaseModel):
    cycle: Optional[Literal["NEDC","WLTP","EPA"]] = None
    range_km: Optional[int] = None
    battery_kwh: Optional[float] = None
    ac_max_kw: Optional[float] = None
    dc_max_kw: Optional[float] = None
    fast_charge_min_10_70: Optional[int] = None 
    source_id: Optional[str] = None

class Chassis(BaseModel):
    wheels_inch: Optional[List[int]] = None  
    front_suspension: Optional[str] = None   
    rear_suspension: Optional[str] = None    
    brakes: Optional[str] = None
    source_id: Optional[str] = None

class Colors(BaseModel):
    exterior_basic: Optional[List[str]] = None
    exterior_premium: Optional[List[str]] = None
    interior: Optional[List[str]] = None
    source_id: Optional[str] = None

class Trim(BaseModel):
    name: str                           
    price_vnd: Optional[int] = None    
    currency: Optional[str] = "VND"
    performance: Optional[Performance] = None
    range_charging: Optional[RangeCharging] = None
    chassis: Optional[Chassis] = None
    features: Optional[List[FeatureItem]] = None
    specs: Optional[List[SpecItem]] = None
    source_id: Optional[str] = None

class ExtractedDoc(BaseModel):
    model: str                          
    page_url: Optional[str] = None
    crawl_date: Optional[str] = None  
    tagline: Optional[str] = None       
    awards: Optional[List[str]] = None

  
    narrative: Optional[dict] = Field(default_factory=dict)

    dimensions: Optional[Dimensions] = None
    colors: Optional[Colors] = None
    trims: Optional[List[Trim]] = None
    warranty: Optional[Warranty] = None

    specs: List[SpecItem] = Field(default_factory=list)
    features: List[FeatureItem] = Field(default_factory=list)
    faqs: List[FAQ] = Field(default_factory=list)

    sources: List[SourceRef] = Field(default_factory=list)