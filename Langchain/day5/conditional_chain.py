from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnableBranch, RunnableLambda
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field
from typing import Literal
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-6-luna")
parser = StrOutputParser()


class Feedback(BaseModel):
    sentiment: Literal["positive", "negative"] = Field(
        description="Give the sentiment of the feedback "
    )


parser2 = PydanticOutputParser(pydantic_object=Feedback)

prompt1 = PromptTemplate(
    template="Classify the sentiment of the following feedback text into position or negative \n{feedback} \n {format_instructions}",
    input_variables=["feedback"],
    partial_variables={"format_instructions": parser2.get_format_instructions()},
)

classifer_chain = prompt1 | model | parser2

# result = classifer_chain.invoke({"feedback": "This is a wonderful phone"})
# print(result.sentiment)


prompt2 = PromptTemplate(
    template="Write an appropriate response to this positive feedback \n {feedback}",
    input_variables=["feedback"],
)


branch_chain = RunnableBranch(
    (lambda x: x.sentiment == "positive", prompt1 | model | parser),
    (lambda x: x.sentiment == "negative", prompt2 | model | parser),
    RunnableLambda(lambda x: "Could not find sentiment"),
)

chain = classifer_chain | branch_chain
result = chain.invoke({"feedback":"This is a terrible phone"})
print(result)
chain.get_graph().print_ascii()
