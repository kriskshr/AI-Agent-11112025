from dotenv import load_dotenv
from pydantic import BaseModel
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from langchain_experimental.agents import create_tool_calling_agent, AgentExecutor


load_dotenv()

class ResearchResponse(BaseModel):
    topic: str
    summary: str
    sources : list[str]
    tools_used: list[str]

llm= ChatOpenAI(model="gpt-4o-mini")
parser = PydanticOutputParser(pydantic_object=ResearchResponse)

prompt = ChatPromptTemplate.from_messages(

[
(
    "System",
    """ 
    you are research assistant that will help in Heart research articles
    Wrap the putput in this format adn provide no tother text \n{format_instructions}
    """,
),
("placeholders", "{chat_history}"),
("human", "{query}"),
("placeholder", "{agent_scratchpad}")

]

).partial(format_instructions=parser.get_format_instructions())

agent= create_tool_calling_agent (
    LLm=llm,
    prompt=prompt,
    tools=[]
)

agent_executor = AgentExecutor(agent=agent, tools=[], verbose=True)

raw_respose = agent_executor({"query":" What is capitaol of INDIA ?"})

print(raw_respose)