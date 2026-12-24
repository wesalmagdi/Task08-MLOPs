import argparse
import logging
from pathlib import Path
from uuid import uuid4
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from langchain_core.messages import HumanMessage
from state import AgentState
from nodes import supervisor_node, data_analyst_node, model_architect_node, mlops_engineer_node, technical_reviewer_node

ROOT = Path(__file__).resolve().parents[1]
workflow = StateGraph(AgentState)
workflow.add_node('Supervisor', supervisor_node)
workers = {'Data_Analyst': data_analyst_node, 'Model_Architect': model_architect_node,
           'MLOps_Engineer': mlops_engineer_node, 'Technical_Reviewer': technical_reviewer_node}
for name, node in workers.items():
    workflow.add_node(name, node)
    workflow.add_edge(name, 'Supervisor')
workflow.add_edge(START, 'Supervisor')
workflow.add_conditional_edges('Supervisor', lambda state: state['next_step'],
                               {**{name: name for name in workers}, 'FINISH': END})
graph = workflow.compile(checkpointer=MemorySaver(), interrupt_before=['Technical_Reviewer'])

def export_graph():
    drawable = graph.get_graph()
    (ROOT / 'architecture.mmd').write_text(drawable.draw_mermaid(), encoding='utf-8')
    try:
        (ROOT / 'architecture.png').write_bytes(drawable.draw_mermaid_png())
    except Exception as exc:
        print(f'PNG rendering unavailable: {exc}. Mermaid source saved; supplied design PNG retained.')

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task')
    parser.add_argument('--auto-approve', action='store_true', help='Resume review checkpoints without interactive input')
    parser.add_argument('--diagram-only', action='store_true')
    args = parser.parse_args()
    if args.diagram_only:
        export_graph()
        return
    logging.basicConfig(force=True, level=logging.INFO, format='%(asctime)s %(message)s', handlers=[logging.StreamHandler(), logging.FileHandler(ROOT / 'execution_log.txt', mode='w', encoding='utf-8')])
    log = logging.getLogger('MLConsult')
    task = args.task or input('ML problem: ')
    if not task.strip():
        parser.error('ML problem cannot be empty')
    config = {'configurable': {'thread_id': str(uuid4())}, 'recursion_limit': 50}
    current_input = {'messages': [HumanMessage(content=task)], 'user_request': task, 'revision_count': 0}
    log.info('Task: %s | Thread: %s', task, config['configurable']['thread_id'])
    try:
        while True:
            for update in graph.stream(current_input, config=config, stream_mode='updates'):
                for name, values in update.items():
                    if name == '__interrupt__':
                        continue
                    if name == 'Supervisor':
                        log.info('[Supervisor] Next: %s', values['next_step'])
                    else:
                        log.info('[%s]\n%s', name, values['messages'][-1].content)
            snapshot = graph.get_state(config)
            if not snapshot.next:
                break
            log.info('Checkpoint paused before %s', snapshot.next)
            if not args.auto_approve and input('Proceed with technical review? (yes/no): ').strip().lower() != 'yes':
                log.info('Stopped by user; no approval claimed.')
                return
            log.info('Resuming same checkpoint thread')
            current_input = None
        state = snapshot.values
        status = state.get('review_status', 'unknown')
        report = f"# ML Proposal\n\nStatus: {status}\n\n## Request\n{task}\n\n## Data plan\n{state.get('data_plan', '')}\n\n## Model plan\n{state.get('model_plan', '')}\n\n## Deployment plan\n{state.get('deployment_plan', '')}\n\n## Review\n{state.get('feedback', '')}\n"
        filename = 'ml_proposal.md' if status == 'approved' else 'unapproved_proposal.md'
        (ROOT / filename).write_text(report, encoding='utf-8')
        log.info('Finished: %s | Revisions: %s | Saved: %s', status, state.get('revision_count', 0), filename)
    except Exception:
        log.exception('Execution failed; no successful run claimed.')
        raise

if __name__ == '__main__':
    main()
