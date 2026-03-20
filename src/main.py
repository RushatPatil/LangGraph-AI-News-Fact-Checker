import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from datamodels.models import FactCheckState
from utils.orchestration import Orchestrator
from langgraph.types import Command
import asyncio
import json
orchestrator_obj = Orchestrator()

agent = orchestrator_obj.edges()

async def main(claim: str,max_claim_decomposer_retries:int):

    config = {"configurable": {"thread_id": "thread-1"}}
    input_ = FactCheckState(original_claim=claim, 
                            messages=[],
                            max_claim_decomposer_retries=max_claim_decomposer_retries,
                            claim_decomposer_retries=0)

    result = await agent.ainvoke(input_, config)

    if result.get('__interrupt__') and len(result['__interrupt__']) > 0:
        usr_conclusion = str(input())
        result = await agent.ainvoke(Command(resume=usr_conclusion), config=config)
    
    print(f"\n✅ Final verdict: \n\n{json.dumps(result, indent=4)}\n\n")
    
    return result


if __name__ == "__main__":
    claim = "Tarantino Used Over 450 Gallons of Fake Blood to Film Kill Bill — And Refused Every Drop of CGI"
    asyncio.run(main(claim,3))

# Does India's new AI model live up to claims of rivalling China's DeepSeek?
# "Novak Djokovic is a serbian Tennis Player?"
# Mission Impossible : A Flop Movie?
# "Mission Impossible: Did It Live Up to the Hype?"
# "Was Mission Impossible Always Destined to Fail?"
# Tarantino Used Over 450 Gallons of Fake Blood to Film Kill Bill — And Refused Every Drop of CGI