from Config.llm import llm
from Graph.Tool.Tools import get_vector_response
from Graph.OutputParser.parsers import FinalOutput
from langgraph.prebuilt.chat_agent_executor import create_react_agent

from Graph.Memory.memory import short_term_memory_store, load_and_save_long_term

tools_list = [get_vector_response]

AgentToolCall = create_react_agent(
    llm,
    tools=tools_list,
    response_format=FinalOutput,
    checkpointer=short_term_memory_store,
    state_modifier=load_and_save_long_term,
)
