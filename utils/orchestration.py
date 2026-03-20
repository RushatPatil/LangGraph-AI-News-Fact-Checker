from langgraph.graph import StateGraph,  START, END
from datamodels.models import FactCheckState
from utils.agents import FactCheckNodes
from langgraph.checkpoint.memory import InMemorySaver


agent_obj = FactCheckNodes( )

class Orchestrator:
    def __init__(self):

        self.memory_agent = agent_obj.memory_agent               # Node
        self.should_continue_edge = agent_obj.should_continue   # conditional edge
        self.human_check_agent = agent_obj.human_check_agent     # Node
        self.claim_decomposer = agent_obj.claim_decomposer       # Node
        self.bias_detector = agent_obj.bias_detector # Node
        self.relevance_detector = agent_obj.relevance_detector # Node
        self.report_generator = agent_obj.report_generator # Node 
        self.merger_node = agent_obj.merger_node           # Node           
        self.should_rerun_composer_run_report_end = agent_obj.should_rerun_composer_run_report_end # conditional edge

    def edges(self):

        graph = StateGraph(FactCheckState)

        graph.add_node("memory_agent",self.memory_agent) 
        graph.add_node("human_check_agent",self.human_check_agent) 
        graph.add_node("claim_decomposer",self.claim_decomposer) 
        graph.add_node("bias_detector",self.bias_detector) 
        graph.add_node("relevance_detector",self.relevance_detector) 
        graph.add_node("merger_node", self.merger_node)
        graph.add_node("report_generator", self.report_generator)

        graph.add_edge(START, "memory_agent")
        graph.add_conditional_edges(
            "memory_agent",
            self.should_continue_edge,
            {
                "human_check_agent":"human_check_agent", 
                "claim_decomposer": "claim_decomposer"
            }
        )
        graph.add_edge("claim_decomposer","bias_detector")
        graph.add_edge("claim_decomposer","relevance_detector")

        graph.add_edge(["relevance_detector","bias_detector"], "merger_node")

        graph.add_conditional_edges(
            "merger_node",
            self.should_rerun_composer_run_report_end,
            {
                "claim_decomposer" : "claim_decomposer",
                END : END,
                "report_generator" :  "report_generator"
            }
        )

        graph.add_edge("report_generator", END)   
        
        agent = graph.compile(checkpointer=InMemorySaver())

        return agent