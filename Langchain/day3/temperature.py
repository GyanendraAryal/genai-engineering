from langchain_openai import ChatOpenAI
from dotenv import load_dotenv

load_dotenv()

model = ChatOpenAI(model="gpt-6-luna")
result = model.invoke("write me 5 line poem about cricket")
print(result.content)
