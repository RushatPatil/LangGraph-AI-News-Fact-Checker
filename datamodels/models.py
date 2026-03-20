from typing import TypedDict, List, Dict, Optional, Annotated
from langchain.messages import AnyMessage, SystemMessage, ToolMessage
from pydantic import BaseModel
import operator

class Source(BaseModel):
    source_id: int
    content: str

class SearchResult(BaseModel):
    query: str
    sources: List[Source]

# State Instantiation
class FactCheckState(TypedDict):
    # ============ INPUT ============
    original_claim: str
    user_context: Optional[Dict]

    # ============ MEMORY CHECK RESULTS ============
    memory_hit: Optional[bool]
    cached_results: Optional[list]  # List of similar claims found
    similarity_scores: Optional[list]

    # ============ CLAIM DECOMPOSER ============
    sub_claims: Optional[List[str]]

    # ============ SEARCH & RETRIEVAL ============
    tavily_results: Optional[List[SearchResult]]

    claim_decomposer_retries : int
    max_claim_decomposer_retries : int
    
    bias_score : int
    bias_score_stat : bool
    relevance_score : int
    relevance_score_stat : bool

    # ============ REPORT WRITER ============
    final_report: Optional[str]

    # ============ METADATA ============
    messages: Annotated[list[AnyMessage], operator.add]  # For agent communication
    errors: Optional[List[str]]
    llm_calls: Optional[int]
    next_agent: Optional[str]