from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser

load_dotenv()

model = ChatOpenAI(model="gpt-6-luna")

prompt = PromptTemplate(
    template="Generate me detail paper on {topic}",
    input_variables=["topic"],
)

parser = StrOutputParser()
chain = prompt | model | parser
# result = chain.invoke({"topic": "LLM research and what it means?"})
# print(result)

for chunk in chain.stream({"topic": "LLM research and what it means?"}):
    print(chunk, end="", flush=True)
