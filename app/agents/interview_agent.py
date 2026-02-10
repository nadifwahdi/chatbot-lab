from base_agent import AgentState, BaseAgent 
from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    AIMessage,
    SystemMessage
)

from dotenv import load_dotenv
import os

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

class InterviewAgent(BaseAgent):
    """An agent specialized for conducting interviews."""
    def name(self) -> str:
        return "InterviewAgent"
    
    def _should_continue(self, state: AgentState) -> str:
        context = state.get("context", {})
        
        if state["step"] >= self.max_steps:
            return "end"

        if context.get("current_phase") == "end":
            return "end"

        if any(isinstance(m, AIMessage) for m in state["messages"]):
            return "end"
        
        last_message = state["messages"][-1]
        if isinstance(last_message, HumanMessage):
            return "continue"
        
        return "end"
    
    def _agent_node(self, state: AgentState) -> AgentState:
        messages = state["messages"]
        context = state.get("context", {})
        
        if self.system_prompt and not any(
            isinstance(m, SystemMessage) for m in messages
        ):
            messages = [SystemMessage(content=self.system_prompt)] + messages
        
        current_phase = context.get("current_phase", "warm-up")
        question_asked = context.get("questions_asked", [])
        
        interview_instructions = SystemMessage(
            content=f"""
            You are an interview assistant for {context.get("name", "the candidate")}, 
            applying for the position of {context.get("applied_position", "software engineer")}. 
            The candidate has {context.get("experience_years", 0)} years of experience.
            Their background summary is: {context.get("background_summary", "No summary available.")}
            Their skills are: {', '.join(context.get("skills", []))}.
            The current phase of the interview is: {current_phase}.
            Questions already asked: {len(question_asked)} out of {context.get("max_questions", 10)}.
            
            interview rules:
            - ask only one question at a time.
            - if the answer is not satisfactory, probe further.
            - the question must relate to the candidate's background and skills.
            - if max questions reached, conclude the interview.
            - do not provide feedback or evaluation during the interview.
            """
        )
        
        messages = [interview_instructions] + messages
        response = self.llm.invoke(messages)
        
        question_asked.append(response.content)
        
        # update phase logic
        if len(question_asked) > context.get("max_questions", 10) - 1:
            context["current_phase"] = "end"
        elif len(question_asked) > context.get("max_questions", 10) - 2:
            context["current_phase"] = "conclusion"
        else:
            context["current_phase"] = "interview"
        
        context["questions_asked"] = question_asked
        context["number_of_questions"] = len(question_asked)
        
        return {
            "messages": messages + [response],
            "context": context,
            "step": state["step"] + 1 ,
        }

if __name__ == "__main__":
    context = {
    "name" : "John Doe",
    "applied_position" : "software engineer",
    "experience_years" : 5,
    "background_summary" : "Experienced software developer with a strong background in backend systems and cloud computing.",
    "skills" : ["Python", "Java", "AWS", "Docker", "Kubernetes"],
    "current_phase" : "warm-up",
    "questions_asked" : [],
    "max_questions" : 5,
    }
    
    # define the llm 
    from langchain_openai import ChatOpenAI
    
    llm = ChatOpenAI(model="gpt-4", api_key=OPENAI_API_KEY)
    agent = InterviewAgent(
        llm=llm,
        system_prompt="You are a professional interview assistant.",
        max_steps=10,
    )
    state = {
        "messages": [HumanMessage(content="Saya siap interview")],
        "context": context,
        "step": 0,
    }

    while True:
        for event in agent.graph.stream(state):
            state = list(event.values())[0]
            
            # check the streaming messages
            print(f"Event: {event}")

            last_msg = state["messages"][-1]
            if last_msg.type == "ai":
                print("\nInterviewer:", last_msg.content)

        # generate a conclusion if the interview is in the conclusion phase
        if state["context"].get("current_phase") == "conclusion":
            conclusion_prompt = SystemMessage(
                content="""
                The interview is concluding. \
                Please provide a brief summary of the candidate's strengths and areas for improvement based on the interview.
                """
            )
            messages = state["messages"] + [conclusion_prompt]
            conclusion_response = llm.invoke(messages)
            print("\nInterviewer (Conclusion):", conclusion_response.content)
        
        # end the interview if the phase is end
        if state["context"].get("current_phase") == "end":
            print("\nInterviewer: Thank you for your time. The interview has concluded.")
            break
        

        user_answer = input("\nJawaban kamu: ")
        state["messages"].append(
            HumanMessage(content=user_answer)
        )

    

    
    