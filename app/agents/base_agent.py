from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage
)

import uuid 
from time import time 

class AgentState(TypedDict):
    messages: List[BaseMessage]
    context: Optional[Dict[str, Any]]
    step: int

class BaseAgent(ABC):
    def __init__(self,
                 llm: BaseChatModel, 
                 tools: Optional[list[BaseTool]] = None, 
                 system_prompt: Optional[str] = None,
                 max_steps: int = 10,
                 ) -> None:
        self.llm = llm
        self.tools = tools
        self.agent_id = str(uuid.uuid4())
        self.system_prompt = system_prompt
        self.max_steps = max_steps 
        self.graph = self._build_graph() 
    
    def _build_graph(self) -> CompiledStateGraph:
        builder = StateGraph(AgentState)
        
        # add agent node, make it the entry point
        builder.add_node(
            "agent",
            self._agent_node
        )
        builder.set_entry_point("agent")
        
        # make a conditional node
        builder.add_conditional_edges(
            "agent",
            self._should_continue,
            {
                "continue": "agent",
                "end": END,
            },
        )
        
        return builder.compile() 

    # agent tnode core logic
    def _agent_node(self, state: AgentState) -> AgentState:
        # prepare messages
        messages = state["messages"]
        if self.system_prompt and not any(
            isinstance(m, SystemMessage) for m in messages
        ):
            messages = [SystemMessage(content=self.system_prompt)] + messages 
        
        response = self.llm.invoke(messages) 
        
        return {
            "messages": messages + [response],
            "context": state.get("context", {}),
            "step": state["step"] + 1 ,
            }
    
    # conditional node logic 
    def _should_continue(self, state: AgentState) -> str:
        if state["step"] >= self.max_steps:
            return "end"
        
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage):
            return "end"
        
        return "continue" 
    
    # run the agent 
    def run(
        self,
        messages: List[BaseMessage],
        context: Optional[Dict[str, Any]] = None,
    ) -> AgentState:
        init_state : AgentState = {
            "messages": messages,
            "context": context or {},
            "step": 0,
        }
        
        return self.graph.invoke(init_state)
    
    # abstract method for custom agent implementations
    @abstractmethod
    def name(self) -> str:
        """Return the name of the agent."""
        pass


