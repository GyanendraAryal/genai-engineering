from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableSequence
from dotenv import load_dotenv

load_dotenv()
model = ChatOpenAI(model="gpt-6-luna")

prompt1 = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"],
)
parser = StrOutputParser()

prompt2 = PromptTemplate(
    template="Expalin the following joke {text}",
    input_variables=["text"],
)

chain = RunnableSequence(prompt1, model, parser, prompt2, model, parser)
result = chain.invoke({"topic": "AI"})
print(result)
