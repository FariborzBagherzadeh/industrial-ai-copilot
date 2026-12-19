from dataclasses import dataclass


@dataclass
class DocumentPage:
    document_name: str
    page_number: int
    text: str
