from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import (
    StrOutputParser,
    JsonOutputParser,
    PydanticOutputParser,
)
from langchain_core.runnables import (
    RunnableSequence,
    RunnableParallel,
    RunnablePassthrough,
    RunnableLambda,
)
from dotenv import load_dotenv

load_dotenv()
model = ChatOpenAI(model="gpt-6-luna")
parser = StrOutputParser()
passthrough = RunnablePassthrough()


def word_counter(text: str) -> int:
    return len(text.split())


# runnable_word_counter = RunnableLambda(word_counter)

prompt1 = PromptTemplate(
    template="Write a joke about {topic}",
    input_variables=["topic"],
)

prompt2 = PromptTemplate(
    template="Expalin the following joke {text}",
    input_variables=["text"],
)

joke_gen_chain = RunnableSequence(prompt1, model, parser)
parallel_chain = RunnableParallel(
    {
        "joke": RunnablePassthrough(),
        "count": RunnableLambda(word_counter),
    }
)
final_chain = RunnableSequence(joke_gen_chain, parallel_chain)
result = final_chain.invoke({"topic": "Irony"})
print(result["joke"])
print(result["count"])
