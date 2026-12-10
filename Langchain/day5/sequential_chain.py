from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-6-luna")

prompt1 = PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=["topic"],
)

prompt2 = PromptTemplate(
    template="Generate me a five pointer summary from the following {report}",
    input_variables=["report"],
)

parser = StrOutputParser()


chain = prompt1 | model | parser | prompt2 | model | parser
result = chain.invoke({"topic": "Business Development officer"})
print(result)
chain.get_graph().print_ascii()
