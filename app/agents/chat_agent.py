from base_agent import AgentState, BaseAgent 
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    SystemMessage,
    BaseMessage,
)
from typing import Optional, Dict, Any 

from dotenv import load_dotenv 
import os 

class ChatAgentWithTools(BaseAgent):

    def name(self) -> str:
        return "ChatAgentWithTools"
    
    def _should_continue(self, state: AgentState) -> str:
        if state["step"] >= self.max_steps:
            return "end"
        
        last_message = state["messages"][-1]

        # check if last message is from AI and does not contain any tool call
        if isinstance(last_message, AIMessage) and not last_message.tool_calls:
            return "end"
        
        return "continue" 
    
    def _agent_node(self, state: AgentState) -> AgentState:
        messages = state["messages"]

        if self.system_prompt and not any(
            isinstance(m, SystemMessage) for m in messages
        ):
            messages = [SystemMessage(content=self.system_prompt)] + messages 
        
        response = self.llm.invoke(messages)

        return {
            "messages": messages + [response],
            "context": state.get("context", {}),
            "step": state["step"] + 1,
        }
    
    def run(
            self,
            messages: list[BaseMessage],
            context: Optional[Dict[str, Any]] = {},
            ) -> AgentState:
        
        state : AgentState = {
            "messages": messages,
            "context": context or {},
            "step": 0,
        }

        return self.graph.invoke(state)
    
if __name__ == "__main__":
    from langchain_openai import ChatOpenAI
    
    load_dotenv()
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    
    name = input("Nama anda: ")
    user_context = {
        "user_name": name,
        "user_preferences": ["gym", "AI", "traveling"],
        "preferred_language": "Indonesian",
    }

    llm = ChatOpenAI(model_name="gpt-3.5-turbo", openai_api_key=OPENAI_API_KEY)
    agent = ChatAgent(
        llm=llm, 
        system_prompt=f"You are a helpful assistant that responds to user based on their context. \
            The user's name is {user_context['user_name']}, their preferences are {', '.join(user_context['user_preferences'])}, \
            and their preferred language is {user_context['preferred_language']}.",
        max_steps=3,
    )
    
    initial_messages = [
        HumanMessage(content="Hi!"),
    ]

    while True:
        # loop to allow continuous conversation
        result_state = agent.run(messages=initial_messages, context=user_context)
        last_message = result_state["messages"][-1]
        print(f"Agent: {last_message.content}")

        # print the step count 
        print(f"Step count: {result_state['step']}")
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit"]:
            print("Exiting the chat. Goodbye!")
            break
            
        if result_state["step"] == agent.max_steps:
            print("Max steps reached!")
            break 

    





