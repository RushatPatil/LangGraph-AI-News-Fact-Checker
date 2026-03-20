from langchain.tools import tool
from langchain.chat_models import init_chat_model
from typing import TypedDict, List, Dict, Optional, Annotated
from langchain.messages import AnyMessage, SystemMessage, ToolMessage, HumanMessage
from langgraph.graph import add_messages
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
import operator
from datamodels.models import FactCheckState
from typing import TypedDict, Optional, Literal, Annotated
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.memory import MemorySaver
import operator
from datetime import datetime
from langgraph.types import Command, interrupt
from langgraph.checkpoint.memory import MemorySaver, InMemorySaver
from utils.chromadb import ChromaDBclass
from utils.get_tools import get_mcp_client
import json

chroma_obj = ChromaDBclass()
collection = chroma_obj.get_chroma_collection()

# MCP tools - will be initialized async when needed
# TODO: Initialize properly in async context when implementing search agents


mcp_client = None
tools = None


class FactCheckNodes:
    """
    Encapsulates all fact-checking agents
    """

    def __init__(self):
        """
        Initialize with shared resources

        Args:
            model: LLM instance
            collection: ChromaDB collection
            tools: MCP Tools instance
        """
        self.model_name = "openai:gpt-4.1"
        self.collection = collection
        self.tools = tools
        self.mcp_client = None
        self.similarity_threshold = 0.85

        self.model = init_chat_model(
                self.model_name,
                temperature=0
            )

    async def initialize_mcp_tools(self):
        """
        Async initialization for MCP tools.
        Call this method when you need to use web search functionality.
        """
        if self.mcp_client is None:
            self.mcp_client = get_mcp_client()
            self.tools = await self.mcp_client.get_tools()
            print("✅ MCP tools initialized successfully\n")
        return self.tools

    def memory_agent(self, state: FactCheckState) -> Dict:
        """Memory check agent"""
        claim = state["original_claim"]
        print(f"\n🔍 Checking memory for: {claim[:60]}...")

        results = self.collection.query(
                query_texts=[claim],
                n_results=3,  # Get top 3 similar claims
                where={
                    "$and" : [
                        {"bias_score": {"$lte": 5}},
                        {"relevance_score": {"$gte": 5}},
                        # {"conclusion": {"$in": ["true", "partially true"]}},
                        {"confidence": {"$in": ["high", "medium"]}}
                    ]
                }, 
                include=["documents", "metadatas", "distances"]
        )

        if not results['ids'][0] or len(results['documents'][0]) == 0:
            print("❌ No similar claims found")
            return {
                "memory_hit": False, # False,
                "cached_results": None,
            }

        cached_results = []
        for doc, metadata, distance in zip(
            results['documents'][0],
            results['metadatas'][0],
            results['distances'][0]
        ):
            similarity =  max(0.0, min(1.0, 1 - distance))

            if similarity >= self.similarity_threshold:
                cached_results.append({
                    "matched_claim": doc,
                    "conclusion": metadata.get("conclusion", ""),
                    "confidence": metadata.get("confidence", ""),
                    "report": metadata.get("report", ""),
                    "bias_score": metadata.get("bias_score", 0),
                    "relevance_score": metadata.get("relevance_score", 0),
                    "similarity": round(similarity, 3)
                })

        if not cached_results:
            return {"memory_hit": False, "cached_results": None} # False

        cached_results.sort(key=lambda x: x['similarity'], reverse=True)

        print(f"✅ Found {len(cached_results)} matches")
        return {
            "memory_hit": True,
            "cached_results": cached_results[:3],
        }

    def should_continue(self, state: FactCheckState):
        memory_hit = state['memory_hit']
        if memory_hit:
            results = state['cached_results']
            #### Display cached results
            print("\n" + "="*70)
            print("👤 HUMAN REVIEW - CACHED RESULTS FOUND")
            print("="*70)
            print(f"\n📋 Original Claim: {state['original_claim']}\n")

            for i, result in enumerate(results, 1):
                print(f"[{i}] Similarity: {result['similarity']:.1%}")
                print(f"    Matched: {result['matched_claim'][:80]}...")
                print(f"    Conclusion: {result['conclusion']} (Confidence: {result['confidence']})")
                print(f"    Bias Score: {result['bias_score']}/10, Relevance Score: {result['relevance_score']}/10")
                if result['report']:
                    print(f"    Report: \n\n{result['report']}...")
                print()
                print("Moving to human_check_agent - should_continue")
            return "human_check_agent"
        else:
            print("Claim Decomposer - should_continue")
            return "claim_decomposer"


    def human_check_agent(self,state: FactCheckState) -> Dict: # state: FactCheckState
        """Human review agent with interrupt"""

        user_input = interrupt(value="Enter 'yes' to use cache, 'no' to continue: ")

        if user_input.lower() == "yes":
            return Command(
                goto=END
            )
        else:
            return Command(goto="claim_decomposer")

    async def claim_decomposer(self,state:FactCheckState):
        
        print("CLAIM DECOMPOSER - Analyzing claim...")
        claim = state["original_claim"]

        claim_retries = state["claim_decomposer_retries"] + 1

        # if self.mcp_client is None:
        tools = await self.initialize_mcp_tools()
        
        system_message = """ 
You are a fact-checking assistant that decomposes claims and uses the **web-search-server** tool to search for evidence.

When given a claim, you must:
1. Decompose it into 3 Tavily questions (natural language questions covering: direct evidence, context/background, and counter-arguments)
2. Decompose it into 3 Wikipedia keyword queries (short phrases for background context)
3. Use the web_search tool to execute searches using your decomposed queries

Make sure to format your output according to the schema required by the **web-search-server** tool.
        """

        agent = create_agent(model="openai:gpt-4.1",tools = tools, system_prompt = system_message)

        user_message = f"""The claim that needs to be decomposed and searched using **web-search-server** is:\n```{claim}```"""

        response = await agent.ainvoke(
                    {"messages": [{"role": "user", "content": user_message}]}
                )
        
        tavily_sub_claims = []
        tavily_results = None
        op = None

        for msg in response['messages']:
            if isinstance(msg,ToolMessage):
                print("*"*100)
                if msg.content[0]['type'] == 'text':
                    op = json.loads(msg.content[0]['text'])

        if isinstance(op,dict):
            if op['status'] == 'success':
                tavily_results = op['data']['tavily_results']
                
        if tavily_results:
            for i in tavily_results:
                tavily_sub_claims.append(i['query'])
        
        return {
            "tavily_results" : tavily_results,
            "sub_claims" : tavily_sub_claims,
            "claim_decomposer_retries" : claim_retries
        }

    def extract_from_tags(self, text: str, tag: str) -> str:
        """
        Extract content between XML-like tags.

        Args:
            text: The text containing tagged content
            tag: The tag name (e.g., 'list', 'output')

        Returns:
            Extracted content or empty string if not found
        """
        import re
        pattern = f"<{tag}>(.*?)</{tag}>"
        match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)

        if match:
            return match.group(1).strip()
        return ""

    def bias_detector(self,state:FactCheckState):

        tavily_results = state['tavily_results']
        claim = state['original_claim'] 

        source_content = []
        for source in tavily_results:
            sources = source['sources']
            for s in sources:
                source_content.append(s['content']) 
        
        system_prompt = """
You are a bias detector. You will be provided with a list of source content, and your task is to score each piece of content and return a list of scores.

The bias score ranges from 0 to 10. Bias can be detected in the following cases:
- When an entity is portrayed in an extremely one-sided manner, to the point where it no longer resembles objective reporting.
- When an entity is referenced using derogatory or loaded language.

Output format :-
<list>\n[.....list of scores as integers assigned to each content......]\n</list>

Example Output :-
<list>\n[.....0, 4, 7, 8, 9.......]\n</list>
"""

        user_prompt = f""" 
List of sources that needs to be evaluated-scored are ```{source_content}```  
"""
        messages = [
          SystemMessage(content=system_prompt),
          HumanMessage(content=user_prompt)
        ]

        response = self.model.invoke(messages)
        response_text = response.content

        list_content = self.extract_from_tags(response_text, "list")

        if list_content:
            try :
                import ast
                scores_list = ast.literal_eval(list_content.strip())
                avg_score = sum(scores_list) / len(scores_list) 
                return {"bias_score" : avg_score,"bias_score_stat" : True}  
            except Exception as e:
                print(f"Error : {e}")
                return {
                    "bias_score_stat" : False,
                    "errors":state.get("errors",[])+[f"Bias score parsing error: {str(e)}"]
                    }
        else:
            print("No <list> tags found in response")
            return {"bias_score_stat" : False,"errors": state.get("errors", []) + ["Bias detector failed to return scores"]}


    def relevance_detector(self,state:FactCheckState):

        tavily_results = state['tavily_results']
        claim = state['original_claim']

        source_content = []
        for source in tavily_results:
            sources = source['sources']
            for s in sources:
                source_content.append(s['content']) 

# - 0 means the source content is completely irrelevant to the claim.
# - 5 means the source content is partially relevant to the claim.
# - 10 means the source content is directly and fully relevant to the claim.
        
        system_prompt = """
You are a relevance evaluator. You will be provided with a claim and a list of source content. Your task is to evaluate how relevant each piece of source content is to the claim, and return a list of relevance scores.

The relevance score ranges from 0 to 10, where:

Relevance can be determined by the following criteria:
- Whether the source content directly supports, refutes, or provides context for the claim.
- Whether the source content discusses the same entities, events, or topics mentioned in the claim.
- Whether the source content provides meaningful evidence or background related to the claim.

Output format:
<list>\n[.....list of relevance scores as integers assigned to each source content......]\n</list>

Example Output:
<list>\n[.....0, 4, 7, 8, 9.......]\n</list>
"""

        user_prompt = f"""
        The claim to be evaluated is: ```{claim}```

        The list of source content that needs to be scored for relevance against the above claim is: ```{source_content}```
    """

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
            ]

        response = self.model.invoke(messages)
        response_text = response.content

        list_content = self.extract_from_tags(response_text, "list")

        if list_content:
            try :
                import ast
                scores_list = ast.literal_eval(list_content.strip())
                avg_score = sum(scores_list) / len(scores_list) 
                return {"relevance_score" : avg_score,"relevance_score_stat":True}  
            except Exception as e:
                print(f"Error : {e}")
                return {"error":state.get("errors",[])+[f"Relevance score parsing error: {str(e)}"],"relevance_score_stat":False}
        else:
            print("No <list> tags found in response")
            return {"errors": state.get("errors", []) + ["Relevance detector failed to return scores"],"relevance_score_stat":False}

    def should_rerun_composer_run_report_end(self,state:FactCheckState):
        
        condition_1 = ((state["bias_score_stat"] == False or state["bias_score"] >= 5) and state["claim_decomposer_retries"] < 3)
        condition_2 = ((state["relevance_score_stat"] == False or state["relevance_score"] <= 5) and state["claim_decomposer_retries"] < 3)

        if condition_1 or condition_2:
            return "claim_decomposer"
        elif state["claim_decomposer_retries"] >= 3:
            return END 
        else:
            return "report_generator"


    def merger_node(self,state:FactCheckState):
        return {}
        #         "relevance_score" : state["relevance_score"],
        #         "relevance_score_stat":state["relevance_score_stat"],
        #         "relevance_retries":state["relevance_retries"],
        #         "bias_score" : state["bias_score"],
        #         "bias_score_stat" : state["bias_score_stat"],
        #         'bias_retries':state["bias_retries"],
        #         "claim_decomposer_retries" : state["claim_decomposer_retries"]

    def report_generator(self, state:FactCheckState):
        print("Report Generator")
        tavily_results = state['tavily_results']
        claim = state['original_claim']
        bias_score = state['bias_score']  
        relevance_score = state['relevance_score']  

        source_content = []
        for source in tavily_results:
            sources = source['sources']
            for s in sources:
                source_content.append(s['content']) 

        system_prompt = """
You are an expert fact-checking analyst. Your task is to generate a structured, objective, and well-reasoned fact-check report based on the provided claim, retrieved evidence, and evaluation scores.

Your report must:
- Clearly state whether the claim is TRUE, FALSE, PARTIALLY TRUE, or UNVERIFIABLE.
- Justify the verdict using the retrieved evidence.
- Take into account the bias and relevance scores when weighing the evidence.
- Be written in a professional, neutral, and journalistic tone.

Scoring context:
- Bias Score (0-10): A higher bias score means the source is more biased and less reliable. Sources with a bias score above 5 should be treated with caution.
- Relevance Score (0-10): A higher relevance score means the source is more relevant to the claim. Sources with a relevance score below 5 should be given less weight.

Report structure:
<report>
**Verdict:** 
<conclusion>\n[TRUE / FALSE / PARTIALLY TRUE / UNVERIFIABLE]\n<\conclusion>

**Confidence Level:** 
<confidence>\n[HIGH / MEDIUM / LOW]\n<\confidence>

**Summary:**
[2-3 sentence summary of the verdict and key reasoning]

**Evidence Analysis:**
[Analyze the retrieved evidence that supports or refutes the claim. Reference specific sources where applicable.]

**END:**
[Final concluding statement explaining why the claim is correct, incorrect, or partially correct based on the evidence.]
</report>
"""

        user_prompt = f"""
Please generate a fact-check report for the following:

**Claim:** ```{claim}```

**Retrieved Evidence (Tavily Results) is in list format - each element in list is a unique source:**
```{source_content}```

**Bias Score:** {bias_score} / 10
(Note: Score above 5 indicates high bias in sources)

**Relevance Score:** {relevance_score} / 10
(Note: Score below 5 indicates low relevance of sources to the claim)

Based on the above information, generate a detailed fact-check report explaining why this claim is correct or incorrect.
"""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
            ]

        response = self.model.invoke(messages)
        response_text = response.content

        report = self.extract_from_tags(response_text, "report")
        confidence = self.extract_from_tags(report, "confidence")
        conclusion = self.extract_from_tags(report, "conclusion")

        # Store in ChromaDB for future memory retrieval
        try:
            import uuid
            from datetime import datetime

            doc_id = str(uuid.uuid4())

            self.collection.add(
                documents=[claim],
                metadatas=[{
                    "report": report if report else "No report generated",
                    "bias_score": float(bias_score),
                    "relevance_score": float(relevance_score),
                    "confidence" : confidence.lower(),
                    "conclusion" : conclusion.lower(),
                    "timestamp": datetime.now().isoformat()
                }],
                ids=[doc_id]
            )

            print(f"💾 Claim stored in ChromaDB (ID: {doc_id[:8]}...)")

        except Exception as e:
            print(f"⚠️ Failed to store claim in ChromaDB: {e}")

        return {
            "final_report" : report
        }