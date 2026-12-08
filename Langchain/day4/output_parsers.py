from langchain_openai import ChatOpenAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

load_dotenv()
# llm = HuggingFaceEndpoint(
#     repo_id="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
#     task="text-generation",
#     # huggingfacehub_api_token=os.getenv("HUGGINGFACEHUB_ACCESS_TOKEN"),
# )
model = ChatOpenAI(model="gpt-6-luna")

template1 = PromptTemplate(
    template="Write a detailed report on {topic}",
    input_variables=["topic"],
)

template2 = PromptTemplate(
    template="Write a five line summary on the following text. /n {text}",
    input_variables=["text"],
)

prompt1 = template1.invoke(
    {"topic": "black hole"},
)

result1 = model.invoke(prompt1)
# print(result1.content)

prompt2 = template2.invoke(
    {"text": result1.content},
)

result2 = model.invoke(prompt2)
print(result2.content)
