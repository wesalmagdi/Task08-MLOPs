from langchain_core.tools import tool

@tool
def validate_proposal(data_plan: str, model_plan: str, deployment_plan: str) -> str:
    """Check that all three required proposal sections are nonempty."""
    missing = [name for name, value in [('Data_Analyst', data_plan), ('Model_Architect', model_plan), ('MLOps_Engineer', deployment_plan)] if not value.strip()]
    return missing[0] if missing else 'COMPLETE'
