from typing import Annotated, TypedDict
from langgraph.graph.message import add_messages

class AgentState(TypedDict, total=False):
    messages: Annotated[list, add_messages]
    user_request: str
    data_plan: str
    model_plan: str
    deployment_plan: str
    review_status: str
    feedback: str
    revision_target: str
    revision_count: int
    next_step: str
