from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel
from dotenv import load_dotenv

load_dotenv()

model1 = ChatOpenAI(model="gpt-6-luna")
model2 = ChatOpenAI(model="gpt-6-luna")

prompt1 = PromptTemplate(
    template="Generate short and simple notes from the following text \n{text}",
    input_variables=["text"],
)

promtp2 = PromptTemplate(
    template="Generate 5 short mcqs from the following \n {text}",
    input_variables=["text"],
)
prompt3 = PromptTemplate(
    template="Merge the provided notes and mcqs into a single document \n {topic} and quiz {quiz}",
    input_variables=["topic", "quiz"],
)

parser = StrOutputParser()

# Parallel chain
parallel_chain = RunnableParallel(
    {
        "topic": prompt1 | model1 | parser,
        "quiz": promtp2 | model2 | parser,
    }
)

# Merge chain
merge_chain = prompt3 | model1 | parser

# Main chain
chain = parallel_chain | merge_chain
text = """
System design is the structured process of defining the architecture, components, interfaces, and data flow of a software application to satisfy specific business and technical requirements. Rather than focusing on individual lines of code, it looks at the big picture of how distributed services interact reliably at scale.
During the design process, software engineers carefully evaluate key trade-offs between availability, consistency, latency, and overall infrastructure cost. Making smart architectural choices early helps prevent severe performance bottlenecks and eliminates single points of failure. Core building blocks commonly include load balancers to distribute incoming network traffic, caching layers to speed up frequent data retrieval, relational or NoSQL databases for persistent storage, message queues for asynchronous background processing, and content delivery networks to serve static assets quickly across the globe.
Effective system design also accounts for continuous observability, automated failover, robust security, and horizontal scaling so applications can handle sudden spikes in user demand without crashing. Whether building a real-time messaging chat platform, a high-definition video streaming service, or a global e-commerce backend, strong architectural planning ensures that modern software systems remain fast, highly resilient, and easy to maintain as both daily user traffic and stored data volumes grow exponentially over time.
"""

result = chain.invoke({"text": text})
print(result)
chain.get_graph().print_ascii()
